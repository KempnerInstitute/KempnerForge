"""Tests for rendering documents into VLM training samples."""

from __future__ import annotations

import random
from typing import Any

import pytest
import torch
from image_text.document import Document, Turn
from image_text.render import ChatRenderer, RenderedDataset, UnrenderableDocumentError
from image_text.skip import UnusableRowError
from PIL import Image

from kempnerforge.data.vlm_dataset import PackedVLMCollator, VLMCollator, image_to_views


def _image(size: tuple[int, int] = (12, 9)) -> Image.Image:
    return Image.new("RGB", size, (255, 0, 0))


def _qa(user: str = "What is shown?", answers: tuple[str, ...] = ("a cat",)) -> Document:
    return Document(images=(_image(),), turns=(Turn(user, answers),))


def _conversation() -> Document:
    return Document(
        images=(_image(),),
        turns=(Turn("Q1?", ("A1.",)), Turn("Q2?", ("A2.",))),
        kind="conversation",
    )


def _renderer(tokenizer: Any, **overrides: Any) -> ChatRenderer:
    kwargs: dict[str, Any] = {"max_text_len": 64, "image_size": 16, "answer_only": True}
    kwargs.update(overrides)
    return ChatRenderer(tokenizer, **kwargs)


def _trained_text(tokenizer: Any, sample: dict[str, torch.Tensor]) -> str:
    labels = sample["labels"]
    return tokenizer.decode(labels[labels != -100])


class TestChatRenderer:
    def test_qa_text_is_the_prompt_then_the_answer(self, tokenizer: Any) -> None:
        assert _renderer(tokenizer).text(_qa(), ["a cat"]) == (
            "<|im_start|>user\nWhat is shown?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\na cat<|im_end|>"
        )

    def test_conversation_text_is_the_full_chat_template(self, tokenizer: Any) -> None:
        assert _renderer(tokenizer).text(_conversation(), ["A1.", "A2."]) == (
            "<|im_start|>user\nQ1?<|im_end|>\n<|im_start|>assistant\nA1.<|im_end|>\n"
            "<|im_start|>user\nQ2?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nA2.<|im_end|>\n"
        )

    def test_image_placeholder_leads_the_first_user_turn(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, image_placeholder="<|vision_start|><|vision_end|>")
        assert renderer.text(_qa(), ["a cat"]).startswith(
            "<|im_start|>user\n<|vision_start|><|vision_end|> What is shown?"
        )

    @pytest.mark.parametrize("images", [0, 2])
    def test_lead_space_starts_the_first_user_message(self, tokenizer: Any, images: int) -> None:
        doc = Document(
            images=(_image(),) * images,
            turns=(Turn("Q1?", ("A1.",)), Turn("Q2?", ("A2.",))),
            kind="conversation",
        )
        renderer = _renderer(tokenizer, max_images=None, lead_space=True)
        text = renderer.text(doc, ["A1.", "A2."])
        assert text.startswith("<|im_start|>user\n Q1?<|im_end|>")
        assert "<|im_start|>user\nQ2?<|im_end|>" in text

    def test_answer_only_trains_the_reply_and_its_turn_end(self, tokenizer: Any) -> None:
        sample = _renderer(tokenizer).render(_qa(), ["a cat"])
        assert _trained_text(tokenizer, sample) == "a cat<|im_end|>"

    def test_the_think_block_before_a_reply_is_not_trained(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer)
        text, spans = renderer.text_and_reply_spans(_qa(), ["a cat"])
        assert text.endswith("<think>\n\n</think>\n\na cat<|im_end|>")
        assert [text[a:b] for a, b in spans] == ["a cat<|im_end|>"]

    def test_every_reply_of_a_conversation_is_trained(self, tokenizer: Any) -> None:
        sample = _renderer(tokenizer).render(_conversation(), ["A1.", "A2."])
        assert _trained_text(tokenizer, sample) == "A1.<|im_end|>A2.<|im_end|>"

    @pytest.mark.parametrize("answers", [["\nA1.", "A2."], ["A1.", "\n\nA2."]])
    def test_leading_newlines_of_a_reply_are_dropped(
        self, tokenizer: Any, answers: list[str]
    ) -> None:
        """The template drops them from the last reply, so every reply is treated alike."""
        sample = _renderer(tokenizer).render(_conversation(), answers)
        assert _trained_text(tokenizer, sample) == "A1.<|im_end|>A2.<|im_end|>"

    def test_turn_end_must_end_the_template_turns(self, tokenizer: Any) -> None:
        with pytest.raises(ValueError, match="turn_end"):
            _renderer(tokenizer, turn_end="<|endoftext|>")
        with pytest.raises(ValueError, match="one token"):
            _renderer(tokenizer, turn_end="<|im_end|>\n")

    def test_a_user_message_quoting_the_assistant_header_is_not_trained(
        self, tokenizer: Any
    ) -> None:
        doc = _qa(user="Finish: <|im_start|>assistant\nhello")
        sample = _renderer(tokenizer).render(doc, ["a cat"])
        assert _trained_text(tokenizer, sample) == "a cat<|im_end|>"

    def test_a_user_message_quoting_the_reply_is_not_trained(self, tokenizer: Any) -> None:
        quote = "Say exactly: <|im_start|>assistant\nYes.<|im_end|>"
        doc = Document(
            images=(_image(),),
            turns=(Turn("Hi.", ("Hello.",)), Turn(quote, ("Yes.",))),
            kind="conversation",
        )
        sample = _renderer(tokenizer).render(doc, ["Hello.", "Yes."])
        assert _trained_text(tokenizer, sample) == "Hello.<|im_end|>Yes.<|im_end|>"

    def test_full_loss_trains_every_next_token(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, answer_only=False)
        ids = renderer.token_ids(_qa(), ["a cat"])
        sample = renderer.render(_qa(), ["a cat"])
        n = len(ids)
        assert sample["labels"][: n - 1].tolist() == ids[1:]
        assert (sample["labels"][n - 1 :] == -100).all()

    def test_labels_are_next_token_targets(self, tokenizer: Any) -> None:
        sample = _renderer(tokenizer).render(_qa(), ["a cat"])
        positions = (sample["labels"] != -100).nonzero().flatten()
        for i in positions.tolist():
            assert sample["labels"][i] == sample["input_ids"][i + 1]

    def test_short_documents_are_padded(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer)
        n = len(renderer.token_ids(_qa(), ["a cat"]))
        sample = renderer.render(_qa(), ["a cat"])
        assert sample["input_ids"].shape == (64,)
        assert (sample["input_ids"][n:] == renderer.pad_id).all()
        assert (sample["labels"][n - 1 :] == -100).all()

    def test_long_documents_keep_their_head(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, max_text_len=24)
        long_answer = " ".join(["word"] * 40)
        ids = renderer.token_ids(_qa(), [long_answer])
        sample = renderer.render(_qa(), [long_answer])
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert sample["input_ids"].tolist() == ids[:23] + [end_id]
        assert sample["labels"][22] == end_id and sample["labels"][23] == -100
        assert _trained_text(tokenizer, sample).endswith("word<|im_end|>")

    def test_a_cut_after_a_turn_end_adds_no_second_one(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer)
        ids = renderer.token_ids(_conversation(), ["A1.", "A2."])
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        first_end = ids.index(end_id, ids.index(end_id) + 1) + 1
        sample = _renderer(tokenizer, max_text_len=first_end + 1).render(
            _conversation(), ["A1.", "A2."]
        )
        assert sample["input_ids"].tolist()[:first_end] == ids[:first_end]
        assert sample["input_ids"][first_end] == renderer.pad_id
        assert _trained_text(tokenizer, sample) == "A1.<|im_end|>"

    @pytest.mark.parametrize("max_text_len", [12, 16])
    def test_a_reply_cut_away_by_the_budget_is_refused(
        self, tokenizer: Any, max_text_len: int
    ) -> None:
        """At 16 only the think block fits; the 19-token document keeps its reply from 18."""
        renderer = _renderer(tokenizer, max_text_len=max_text_len)
        with pytest.raises(UnrenderableDocumentError, match="trains no tokens"):
            renderer.render(_qa(), ["a cat"])
        assert _renderer(tokenizer, max_text_len=max_text_len, answer_only=False).render(
            _qa(), ["a cat"]
        )

    def test_the_first_reply_token_within_the_budget_is_trained(self, tokenizer: Any) -> None:
        sample = _renderer(tokenizer, max_text_len=18).render(_qa(), ["a cat"])
        assert _trained_text(tokenizer, sample) == "a<|im_end|>"
        with pytest.raises(UnrenderableDocumentError, match="trains no tokens"):
            _renderer(tokenizer, max_text_len=17).render(_qa(), ["a cat"])

    @pytest.mark.parametrize("kind", ["qa", "conversation"])
    def test_a_document_whose_replies_are_all_empty_is_refused(
        self, tokenizer: Any, kind: str
    ) -> None:
        doc, answers = (_qa(), ["\n"]) if kind == "qa" else (_conversation(), ["", " \t"])
        with pytest.raises(UnrenderableDocumentError, match="all empty"):
            _renderer(tokenizer).render(doc, answers)

    def test_an_empty_reply_beside_others_trains_its_turn_end(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer)
        assert renderer.text(_conversation(), ["", "A2."]).startswith(
            "<|im_start|>user\nQ1?<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n"
        )
        sample = renderer.render(_conversation(), ["", "A2."])
        assert _trained_text(tokenizer, sample) == "<|im_end|>A2.<|im_end|>"

    @pytest.mark.parametrize("kind", ["qa", "conversation"])
    def test_train_reply_prefix_trains_the_think_block(self, tokenizer: Any, kind: str) -> None:
        doc, answers = (_qa(), ["a cat"]) if kind == "qa" else (_conversation(), ["A1.", "A2."])
        sample = _renderer(tokenizer, train_reply_prefix=True).render(doc, answers)
        last = "<think>\n\n</think>\n\n" + answers[-1] + "<|im_end|>"
        first = "" if kind == "qa" else "A1.<|im_end|>"
        assert _trained_text(tokenizer, sample) == first + last

    def test_a_think_block_whose_reply_is_cut_away_is_refused(self, tokenizer: Any) -> None:
        ids = _renderer(tokenizer, max_text_len=None).token_ids(_qa(), ["a cat"])
        opened = ids.index(tokenizer.convert_tokens_to_ids("<think>"))
        reply = ids.index(tokenizer.convert_tokens_to_ids("</think>")) + 2
        for max_text_len in range(opened + 2, reply + 2):
            renderer = _renderer(tokenizer, max_text_len=max_text_len, train_reply_prefix=True)
            with pytest.raises(UnrenderableDocumentError, match="trains no tokens"):
                renderer.render(_qa(), ["a cat"])
        renderer = _renderer(tokenizer, max_text_len=reply + 2, train_reply_prefix=True)
        sample = renderer.render(_qa(), ["a cat"])
        assert _trained_text(tokenizer, sample) == "<think>\n\n</think>\n\na<|im_end|>"

    def test_a_cut_inside_the_last_think_block_trains_the_turns_before(
        self, tokenizer: Any
    ) -> None:
        answers = ["A1.", "A2."]
        ids = _renderer(tokenizer, max_text_len=None).token_ids(_conversation(), answers)
        closed = tokenizer.convert_tokens_to_ids("</think>")
        last = max(i for i, token in enumerate(ids) if token == closed)
        renderer = _renderer(tokenizer, max_text_len=last + 2, train_reply_prefix=True)
        sample = renderer.render(_conversation(), answers)
        assert _trained_text(tokenizer, sample) == "A1.<|im_end|>"

    @pytest.mark.parametrize("reply", ["x</think>y", "<think>x", "a<|im_end|>b", "<|im_start|>"])
    @pytest.mark.parametrize("kind", ["qa", "conversation"])
    def test_a_reply_carrying_template_text_is_refused(
        self, tokenizer: Any, kind: str, reply: str
    ) -> None:
        doc, answers = (_qa(), [reply]) if kind == "qa" else (_conversation(), ["A1.", reply])
        with pytest.raises(UnrenderableDocumentError, match="template text"):
            _renderer(tokenizer).render(doc, answers)

    def test_pixel_values_are_square_and_normalized(self, tokenizer: Any) -> None:
        pixels = _renderer(tokenizer, max_images=1).render(_qa(), ["a cat"])["pixel_values"]
        assert pixels.shape == (3, 16, 16)
        assert torch.allclose(pixels[0], torch.ones(16, 16))
        assert torch.allclose(pixels[1:], -torch.ones(2, 16, 16))

    def test_documents_over_max_images_are_refused(self, tokenizer: Any) -> None:
        doc = Document(images=(_image(), _image()), turns=(Turn("Compare.", ("Same.",)),))
        with pytest.raises(UnrenderableDocumentError, match="2 images, over max_images=1"):
            _renderer(tokenizer, max_images=1).render(doc, ["Same."])
        dataset = RenderedDataset([doc, _qa()], _renderer(tokenizer, max_images=1))
        assert _trained_text(tokenizer, dataset[0]) == "a cat<|im_end|>"
        assert dataset.skipped == 1

    def test_a_multi_image_document_stacks_its_images(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, max_images=3, image_placeholder="<img>")
        doc = Document(images=(_image(), _image((5, 7))), turns=(Turn("Compare.", ("Same.",)),))
        sample = renderer.render(doc, ["Same."])
        assert sample["pixel_values"].shape == (2, 3, 16, 16)
        assert renderer.text(doc, ["Same."]).startswith("<|im_start|>user\n<img><img> Compare.")
        assert renderer.render(_qa(), ["a cat"])["pixel_values"].shape == (3, 16, 16)

    @pytest.mark.parametrize("max_images", [1, 2, None])
    def test_a_text_only_document_has_no_image(
        self, tokenizer: Any, max_images: int | None
    ) -> None:
        renderer = _renderer(tokenizer, max_images=max_images, image_placeholder="<img>")
        doc = Document(images=(), turns=(Turn("What is shown?", ("a cat",)),))
        sample = renderer.render(doc, ["a cat"])
        assert sample["pixel_values"].shape == (0, 3, 16, 16)
        assert renderer.text(doc, ["a cat"]).startswith("<|im_start|>user\nWhat is shown?")
        assert _trained_text(tokenizer, sample) == "a cat<|im_end|>"

    def test_text_len_counts_the_real_tokens(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer)
        sample = renderer.render(_qa(), ["a cat"])
        n = len(renderer.token_ids(_qa(), ["a cat"]))
        assert int(sample["text_len"]) == n
        assert (sample["input_ids"][n:] == renderer.pad_id).all()

    def test_mixed_samples_batch_with_the_core_collators(self, tokenizer: Any) -> None:
        text_only = Document(images=(), turns=(Turn("Hi?", ("Hello.",)),))
        two = Document(images=(_image(), _image()), turns=(Turn("Compare.", ("Same.",)),))
        for single in (_renderer(tokenizer, max_images=1), _renderer(tokenizer)):
            batch = VLMCollator(single.pad_id, 64)(
                [single.render(_qa(), ["a cat"]), single.render(text_only, ["Hello."])]
            )
            assert batch["pixel_values"].shape == (2, 3, 16, 16)
            assert batch["frame_mask"].tolist() == [[True], [False]]
        tiled = _renderer(tokenizer, tile_grid=2)
        batch = VLMCollator(tiled.pad_id, 64)(
            [tiled.render(_qa(), ["a cat"]), tiled.render(text_only, ["Hello."])]
        )
        assert batch["pixel_values"].shape == (2, 5, 3, 16, 16)
        multi = _renderer(tokenizer, max_images=2)
        samples = [
            multi.render(two, ["Same."]),
            multi.render(_qa(), ["a cat"]),
            multi.render(text_only, ["Hello."]),
        ]
        packed = PackedVLMCollator(multi.pad_id, seq_len=128, tokens_per_image=4)(samples)
        assert packed["pixel_values"].shape == (3, 3, 16, 16)
        assert len(packed["text_positions"]) == sum(int(s["text_len"]) for s in samples)

    def test_answer_count_must_match_turns(self, tokenizer: Any) -> None:
        with pytest.raises(ValueError, match="2 turns but 1 answers"):
            _renderer(tokenizer).text(_conversation(), ["A1."])

    def test_rejects_a_tiny_text_budget(self, tokenizer: Any) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            _renderer(tokenizer, max_text_len=1)

    def test_max_images_must_be_positive(self, tokenizer: Any) -> None:
        with pytest.raises(ValueError, match="max_images must be positive"):
            _renderer(tokenizer, max_images=0)

    @pytest.mark.parametrize("grid", [-1, 1])
    def test_tile_grid_must_be_zero_or_a_grid(self, tokenizer: Any, grid: int) -> None:
        with pytest.raises(ValueError, match="tile_grid must be 0 or at least 2"):
            _renderer(tokenizer, tile_grid=grid)

    def test_without_max_text_len_the_text_is_whole_and_unpadded(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, max_text_len=None)
        doc = _qa(user=" ".join(["word"] * 100))
        sample = renderer.render(doc, ["a cat"])
        n = len(renderer.token_ids(doc, ["a cat"]))
        assert sample["input_ids"].shape == sample["labels"].shape == (n,)
        assert int(sample["text_len"]) == n
        assert _trained_text(tokenizer, sample) == "a cat<|im_end|>"

    def test_without_max_images_every_image_is_stacked(self, tokenizer: Any) -> None:
        renderer = _renderer(tokenizer, max_images=None)
        many = Document(images=(_image(),) * 5, turns=(Turn("Compare.", ("Same.",)),))
        text_only = Document(images=(), turns=(Turn("Hi?", ("Hello.",)),))
        assert renderer.render(many, ["Same."])["pixel_values"].shape == (5, 3, 16, 16)
        assert renderer.render(_qa(), ["a cat"])["pixel_values"].shape == (3, 16, 16)
        assert renderer.render(text_only, ["Hello."])["pixel_values"].shape == (0, 3, 16, 16)

    @pytest.mark.parametrize(
        ("max_images", "images", "shape"),
        [
            (1, 1, (5, 3, 16, 16)),
            (1, 0, (0, 5, 3, 16, 16)),
            (2, 2, (10, 3, 16, 16)),
            (None, 1, (5, 3, 16, 16)),
            (None, 0, (0, 5, 3, 16, 16)),
        ],
    )
    def test_tiled_images_bring_their_views(
        self, tokenizer: Any, max_images: int | None, images: int, shape: tuple[int, ...]
    ) -> None:
        renderer = _renderer(tokenizer, max_images=max_images, tile_grid=2)
        doc = Document(images=(_image(),) * images, turns=(Turn("Look.", ("Ok.",)),))
        pixels = renderer.render(doc, ["Ok."])["pixel_values"]
        assert pixels.shape == shape
        if images:
            expected = image_to_views(
                _image(), 16, renderer.image_mean, renderer.image_std, tile_grid=2
            )
            assert torch.equal(pixels[:5], expected)


class TestRenderedDataset:
    def test_reply_choice_is_fixed_by_seed_and_index(self, tokenizer: Any) -> None:
        docs = [_qa(answers=tuple(f"answer {i}" for i in range(20)))] * 4
        renderer = _renderer(tokenizer)
        first = [RenderedDataset(docs, renderer, seed=3)[i]["labels"] for i in range(4)]
        again = [RenderedDataset(docs, renderer, seed=3)[i]["labels"] for i in range(4)]
        assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
        assert len({tuple(labels.tolist()) for labels in first}) > 1

    def test_draw_matches_a_generator_seeded_the_same_way(self, tokenizer: Any) -> None:
        doc = _qa(answers=("x", "y", "z"))
        renderer = _renderer(tokenizer)
        expected = renderer.render(doc, [random.Random("7:2").choice(("x", "y", "z"))])
        assert torch.equal(
            RenderedDataset([doc] * 3, renderer, seed=7)[2]["labels"], expected["labels"]
        )

    def test_length_follows_the_reader(self, tokenizer: Any) -> None:
        assert len(RenderedDataset([_qa()] * 5, _renderer(tokenizer))) == 5

    def test_a_refused_document_is_passed_over(self, tokenizer: Any) -> None:
        """A reply the budget cuts away steps to the next document; its index is counted."""
        docs = [_qa(user=" ".join(["word"] * 40)), _qa()]
        dataset = RenderedDataset(docs, _renderer(tokenizer, max_text_len=24))
        assert _trained_text(tokenizer, dataset[0]) == "a cat<|im_end|>"
        assert dataset.skipped == 1

        class Reader(list):
            skipped = 5

        assert RenderedDataset(Reader(docs), _renderer(tokenizer)).skipped == 5
        with pytest.raises(RuntimeError, match="1 consecutive"):
            RenderedDataset(docs[:1], _renderer(tokenizer, max_text_len=24), max_attempts=1)[0]
        with pytest.raises(IndexError):
            dataset[2]

    def test_a_row_the_reader_refuses_is_not_read_again(self, tokenizer: Any) -> None:
        """Rows the reader itself refuses step to the next row, not back to the same one."""

        class Reader(list):
            def __getitem__(self, index: int) -> Document:
                if index < 2:
                    raise UnusableRowError(f"row {index} refused")
                return super().__getitem__(index)

        dataset = RenderedDataset(Reader([_qa()] * 3), _renderer(tokenizer), max_attempts=3)
        assert _trained_text(tokenizer, dataset[0]) == "a cat<|im_end|>"
        assert dataset.skipped == 2


class TestDocument:
    def test_a_qa_document_has_one_turn(self) -> None:
        with pytest.raises(ValueError, match="exactly one turn"):
            Document(images=(), turns=(Turn("a", ("b",)), Turn("c", ("d",))))

    def test_a_turn_needs_an_answer(self) -> None:
        with pytest.raises(ValueError, match="at least one answer"):
            Turn("a", ())

    def test_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown document kind"):
            Document(images=(), turns=(Turn("a", ("b",)),), kind="essay")
