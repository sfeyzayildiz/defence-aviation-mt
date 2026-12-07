"""Harvest DergiPark records over OAI-PMH and journal licences from journal pages.

The bronze files keep the field names of the first harvest (dergi, basliklar, ozetler, ...);
silver.sql renames them.
"""

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone

import requests
import yaml

NS = {'o': 'http://www.openarchives.org/OAI/2.0/', 'dc': 'http://purl.org/dc/elements/1.1/'}

# Journal discovery: round 1 used AVIATION_DEFENCE_PATTERN, round 2 the broader
# SECURITY_PATTERN minus EXCLUDE_PATTERN. The final selection lives in configs/default.yaml.
AVIATION_DEFENCE_PATTERN = re.compile(
    r'havac|uzay|aviation|aerospace|aeronaut|savunma|defen[cs]e|\bharp\b', re.I
)
SECURITY_PATTERN = re.compile(
    r'güvenlik|security|asker|military|strateji|strategic|jandarma|istihbarat|intelligence|'
    r'terör|terror|siber|cyber|naval|pilot|uçak|aircraft|drone|insansız|unmanned|füze|missile|'
    r'radar|roket|rocket|uydu|satellite',
    re.I,
)
EXCLUDE_PATTERN = re.compile(
    r'gıda|food|iş sağlığı|occupational|sosyal güvenlik|social security|hasta|patient|ilaç|'
    r'tarım|işletme|business|pazarlama|marketing',
    re.I,
)
CC_LICENCE_URL = re.compile(r'creativecommons\.org/licenses/([a-z-]+)/(\d\.\d)')


def turkish_lower(text):
    return text.replace('İ', 'i').replace('I', 'ı').lower()


def matches(pattern, name):
    return bool(pattern.search(name) or pattern.search(turkish_lower(name)))


def get_xml(url, params, max_retries):
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=60)
            if response.status_code == 200:
                return ET.fromstring(response.content)
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'OAI request failed {max_retries} times: {params}')


def resumption_token(root):
    token = root.find('.//o:resumptionToken', NS)
    if token is None or not (token.text or '').strip():
        return None
    return token.text.strip()


def list_sets(config):
    url, delay = config['oai_url'], config['request_delay_seconds']
    sets = {}
    params = {'verb': 'ListSets'}
    while True:
        root = get_xml(url, params, config['max_retries'])
        for item in root.iter(f'{{{NS["o"]}}}set'):
            spec = item.findtext('o:setSpec', default='', namespaces=NS)
            sets[spec] = item.findtext('o:setName', default='', namespaces=NS)
        token = resumption_token(root)
        if token is None:
            return sets
        params = {'verb': 'ListSets', 'resumptionToken': token}
        time.sleep(delay)


def candidate_journals(sets):
    candidates = {}
    for spec, name in sets.items():
        if matches(AVIATION_DEFENCE_PATTERN, name):
            candidates[spec] = name
        elif matches(SECURITY_PATTERN, name) and not matches(EXCLUDE_PATTERN, name):
            candidates[spec] = name
    return candidates


def dc_values(record, tag):
    return [e.text.strip() for e in record.findall(f'.//dc:{tag}', NS) if (e.text or '').strip()]


def parse_record(journal, record):
    header = record.find('o:header', NS)
    if header.get('status') == 'deleted':
        return None
    return {
        'dergi': journal,
        'oai_id': header.findtext('o:identifier', default='', namespaces=NS),
        'basliklar': dc_values(record, 'title'),
        'ozetler': dc_values(record, 'description'),
        'konular': dc_values(record, 'subject'),
        'dil': dc_values(record, 'language'),
        'tarih': dc_values(record, 'date'),
        'link': dc_values(record, 'identifier'),
    }


def harvest_journal(journal, config, out):
    params = {'verb': 'ListRecords', 'metadataPrefix': 'oai_dc', 'set': journal}
    count = 0
    while True:
        root = get_xml(config['oai_url'], params, config['max_retries'])
        if root.find('.//o:error', NS) is not None:
            return count
        for record in root.iter(f'{{{NS["o"]}}}record'):
            row = parse_record(journal, record)
            if row is not None:
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                count += 1
        token = resumption_token(root)
        if token is None:
            return count
        params = {'verb': 'ListRecords', 'resumptionToken': token}
        time.sleep(config['request_delay_seconds'])


def extract_licence(html_text):
    """Return the most frequent Creative Commons licence linked on a page, or (None, None)."""
    found = Counter(CC_LICENCE_URL.findall(html_text))
    if not found:
        return None, None
    (code, version), _ = found.most_common(1)[0]
    label = f'CC {code.upper()} {version}'
    return label, f'https://creativecommons.org/licenses/{code}/{version}/'


def fetch_journal_licence(journal, config):
    """Try the English and Turkish journal pages; some journals show the licence on one only."""
    row = {'journal': journal, 'page_url': None, 'licence': None, 'licence_url': None}
    for template in config['journal_page_urls']:
        page_url = template.format(journal=journal)
        try:
            response = requests.get(page_url, timeout=60, headers={'User-Agent': 'Mozilla/5.0'})
        except requests.RequestException:
            continue
        if response.status_code != 200:
            continue
        row['page_url'] = page_url
        row['licence'], row['licence_url'] = extract_licence(response.text)
        if row['licence']:
            break
        time.sleep(config['request_delay_seconds'])
    row['fetched_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['discover', 'records', 'licences'])
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--out', help='output .jsonl file')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))
    harvest_config = config['harvest']
    journals = sorted(config['journals'])

    if args.command == 'discover':
        for spec, name in sorted(candidate_journals(list_sets(harvest_config)).items()):
            print(f'{spec}\t{name}')
        return

    out_path = (
        args.out
        or {
            'records': f'{config["paths"]["bronze_dir"]}/harvest_new.jsonl',
            'licences': f'{config["paths"]["bronze_dir"]}/journal_licences.jsonl',
        }[args.command]
    )
    with open(out_path, 'w', encoding='utf-8') as out:
        for journal in journals:
            if args.command == 'records':
                print(journal, harvest_journal(journal, harvest_config, out))
            else:
                row = fetch_journal_licence(journal, harvest_config)
                print(journal, row['licence'])
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
            time.sleep(harvest_config['request_delay_seconds'])


if __name__ == '__main__':
    main()
