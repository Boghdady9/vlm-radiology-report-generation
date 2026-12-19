"""Generate one report per image."""

import csv

from vlm_rrg.data import inference_messages, read_image


def generate_report(model, processor, image, prompt, decoding):
    text = processor.apply_chat_template(inference_messages(prompt), add_generation_prompt=True)
    inputs = processor(image, text, add_special_tokens=False, return_tensors="pt").to("cuda")
    tokens = model.generate(**inputs, **decoding)
    new_tokens = tokens[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def write_reports(rows, generate, output):
    """Write study_id,report rows. The final name appears only when all are done."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with partial.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["study_id", "report"])
        for row in rows:
            writer.writerow([row["study_id"], generate(read_image(row["image"]))])
            stream.flush()
    partial.replace(output)
