"""Turkish -> English in the browser with every check visible: punctuation fix, translation, gate,
second attempt.

The demo uses plain NLLB-200 with the punctuation fix. It had the fewest confirmed critical errors
of the NLLB variants, and the LoRA weights are not published. NLLB-200 is for non-commercial use.

  pip install -e '.[models,demo]'
  python -m defence_mt.demo            then open http://127.0.0.1:7860
"""

import argparse

from defence_mt.clean import split_sentences
from defence_mt.gate import load_settings, prepare, review
from defence_mt.retry import choose

HEADERS = ['Turkish', 'English', 'Gate', 'First attempt']
EXAMPLES = [
    'Uçuş emniyeti 2019–2023 döneminde %15 arttı.',
    'Bu çalışma havacılık operasyonlarında emniyet kültürünü incelemektedir.',
    'YZ tabanlı karar destek sistemi, ÇKKV yöntemiyle değerlendirildi.',
]


class Translator:
    """NLLB-200 kept in memory; `beams` returns the best candidates for each sentence."""

    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from defence_mt.safety_set import MODELS

        spec = MODELS['M2']
        self.torch = torch
        self.max_source, self.max_target = spec['limits']
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec['id'], revision=spec['revision'], src_lang='tur_Latn', tgt_lang='eng_Latn'
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            spec['id'], revision=spec['revision'], dtype=torch.float32
        ).eval()

    def beams(self, texts, count):
        batch = self.tokenizer(
            texts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_source,
        ).to(self.model.device)
        with self.torch.inference_mode():
            ids = self.model.generate(
                **batch,
                num_beams=max(4, count),
                num_return_sequences=count,
                max_new_tokens=self.max_target,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids('eng_Latn'),
            )
        texts_out = [t.strip() for t in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
        return [texts_out[i : i + count] for i in range(0, len(texts_out), count)]


def translate_checked(text, beams, settings, candidates=12):
    """One row per sentence: source, final translation, open flags, first attempt if replaced."""
    sentences = [s for line in text.splitlines() for s in split_sentences(line) if s.strip()]
    if not sentences:
        return []
    first = [found[0] for found in beams([prepare(s, settings) for s in sentences], 1)]
    rows = []
    for source, attempt in zip(sentences, first, strict=True):
        final = attempt
        if not review(source, attempt, settings).ok:
            found = beams([prepare(source, settings)], candidates)[0]
            final = choose(source, attempt, found, settings)
        flags = review(source, final, settings).flags
        verdict = '; '.join(f.message for f in flags) or 'no flags'
        rows.append([source, final, verdict, attempt if final != attempt else ''])
    return rows


def build(run):
    """The page. run maps a Turkish text to the rows of translate_checked."""
    import gradio as gr

    with gr.Blocks(title='Turkish–English MT with checks') as page:
        gr.Markdown(
            '# Turkish–English MT for defence and aviation text\n'
            'NLLB-200 with a punctuation fix. The gate compares numbers, percentages, units and '
            'acronyms with the source and checks "emniyet" (safety). A flagged sentence gets a '
            'second attempt. No flag does not mean that the translation is correct. '
            'Non-commercial use only (CC BY-NC 4.0).'
        )
        text = gr.Textbox(lines=5, label='Turkish text')
        gr.Examples([[e] for e in EXAMPLES], inputs=text)
        button = gr.Button('Translate', variant='primary')
        table = gr.Dataframe(
            headers=HEADERS,
            column_widths=['30%', '30%', '15%', '25%'],
            wrap=True,
            label='Checked translation',
        )
        button.click(run, text, table)
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args(argv)
    translator, settings = Translator(), load_settings()
    page = build(lambda text: translate_checked(text, translator.beams, settings))
    page.launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    main()
