import traceback

from tests.helpers import WorkspaceTest
from vlm_rrg.data import ConversationDataset, inference_messages, read_image, read_manifest

PROMPT = {"system": None, "instruction": "Describe."}


class ManifestTest(WorkspaceTest):
    def test_training_rows(self):
        path = self.manifest('study_id,image,report\n001,image.png,"word, word"\n')
        rows = read_manifest(path, training=True)
        self.assertEqual([(r["study_id"], r["report"]) for r in rows], [("001", "word, word")])

    def test_inference_never_accepts_reference_text(self):
        path = self.manifest("study_id,image,report\n1,image.png,secret\n")
        with self.assertRaises(ValueError):
            read_manifest(path, training=False)

    def test_bad_records(self):
        (self.dir / "text.png").write_text("not an image")
        for body in ("", "1,image.png\n1,image.png", "1,../image.png", ",image.png", "1,missing.png",
                     "1,image.png,extra", "1,/etc/hosts", "1,text.png"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                read_manifest(self.manifest("study_id,image\n" + body), training=False)

    def test_errors_do_not_repeat_record_contents(self):
        path = self.manifest("study_id,image\nPATIENT7,missing.png\n")
        with self.assertRaises(ValueError) as caught:
            read_manifest(path, training=False)
        self.assertNotIn("PATIENT7", str(caught.exception))
        self.assertIn("line 2", str(caught.exception))

    def test_unreadable_images_do_not_reveal_their_path(self):
        patient = "p" + "10001"  # split, so that a traceback quoting this file cannot contain it
        image = self.dir / f"{patient}.png"
        image.write_text("not an image")
        path = self.manifest(f"study_id,image\n1,{image.name}\n")
        for read in (lambda: read_manifest(path, training=False), lambda: read_image(image)):
            with self.assertRaises(ValueError) as caught:
                read()
            printed = "".join(traceback.format_exception(caught.exception))
            self.assertNotIn(patient, printed)


class MessageTest(WorkspaceTest):
    def test_training_puts_text_before_the_image(self):
        rows = read_manifest(self.manifest("study_id,image,report\n1,image.png,ok\n"), training=True)
        dataset = ConversationDataset(rows, PROMPT)
        self.assertEqual(len(dataset), 1)
        user, assistant = dataset[0]["messages"]
        self.assertEqual([part["type"] for part in user["content"]], ["text", "image"])
        self.assertEqual(user["content"][1]["image"].mode, "RGB")
        self.assertEqual(user["content"][1]["image"].size, (10, 8))
        self.assertEqual(assistant["content"][0]["text"], "ok")

    def test_inference_puts_the_image_before_text(self):
        (user,) = inference_messages(PROMPT)
        self.assertEqual([part["type"] for part in user["content"]], ["image", "text"])

    def test_system_prompt_is_added_when_set(self):
        messages = inference_messages({**PROMPT, "system": "Be brief."})
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
