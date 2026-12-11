import unittest

from src.indexing.vector_indexer import ProcessorMixin
from src.ingestion.chunker import (
    extract_neighbor_text_from_content_list,
    extract_section_path_from_content_list,
    format_table_body,
    get_equation_text_and_format,
    get_table_body,
    normalize_caption_list,
    separate_content,
)


class ContentListAliasHandlingTests(unittest.TestCase):
    def test_separate_content_ignores_null_text_values(self):
        text, multimodal = separate_content(
            [
                {"type": "text", "text": None},
                {"type": "text", "text": "kept"},
            ]
        )

        self.assertEqual(text, "kept")
        self.assertEqual(multimodal, [])

    def test_separate_content_preserves_original_content_list_index(self):
        content = [
            {"type": "text", "text": "Before"},
            {"type": "image", "img_path": "/tmp/figure.png"},
            {"type": "text", "text": "After"},
            {"type": "table", "table_body": "| A | B |"},
        ]

        _, multimodal = separate_content(content)

        self.assertEqual([item["_content_list_index"] for item in multimodal], [1, 3])
        self.assertNotIn("_content_list_index", content[1])

    def test_table_alias_and_string_caption_feed_chunk_template(self):
        processor = ProcessorMixin()
        chunk = processor._apply_chunk_template(
            "table",
            {
                "table_data": [["Method", "Score"], ["DMSUsingRAG", "95.2"]],
                "table_caption": "Performance table",
                "table_footnote": "Synthetic example",
            },
            "The table compares scores.",
        )

        self.assertEqual(get_table_body({"table_data": [["A", "B"]]}), [["A", "B"]])
        self.assertEqual(
            format_table_body([["A", "B"], ["C", "D"]]),
            "| A | B |\n| --- | --- |\n| C | D |",
        )
        self.assertEqual(format_table_body("| A | B |"), "| A | B |")
        self.assertEqual(
            normalize_caption_list("Performance table"), ["Performance table"]
        )
        self.assertIn("| Method | Score |", chunk)
        self.assertIn("| DMSUsingRAG | 95.2 |", chunk)
        self.assertIn("Performance table", chunk)
        self.assertNotIn("P, e, r, f", chunk)
        self.assertIn("Synthetic example", chunk)

    def test_equation_latex_alias_is_not_dropped_from_chunk_template(self):
        processor = ProcessorMixin()

        text_item = {"text": "E = mc^2", "text_format": "latex"}
        equation_text, equation_format = get_equation_text_and_format(text_item)
        self.assertEqual(equation_text, "E = mc^2")
        self.assertEqual(equation_format, "latex")

        latex_only_item = {"latex": "E = mc^2"}
        equation_text, equation_format = get_equation_text_and_format(latex_only_item)
        self.assertEqual(equation_text, "E = mc^2")
        self.assertEqual(equation_format, "latex")

        chunk = processor._apply_chunk_template(
            "equation", latex_only_item, "A physics equation."
        )
        self.assertIn("E = mc^2", chunk)
        self.assertIn("Format: latex", chunk)
        self.assertIn("A physics equation.", chunk)

        equation_alias_item = {"equation": "x^2 + y^2 = 1"}
        equation_text, _ = get_equation_text_and_format(equation_alias_item)
        self.assertEqual(equation_text, "x^2 + y^2 = 1")

    def test_image_items_get_section_path_and_neighbor_text_metadata(self):
        content = [
            {"type": "text", "text": "1 Introduction", "text_level": 1},
            {"type": "text", "text": "background paragraph"},
            {"type": "text", "text": "2 Method", "text_level": 1},
            {"type": "text", "text": "2.1 Setup", "text_level": 2},
            {"type": "text", "text": "setup details before image"},
            {
                "type": "image",
                "img_path": "/tmp/figure_30_1.png",
                "image_caption": ["Figure 30.1 Ablation curve"],
            },
            {"type": "text", "text": "discussion after image"},
        ]

        _, multimodal = separate_content(content)
        image_item = multimodal[0]

        self.assertEqual(
            image_item["_section_path"],
            "2 Method > 2.1 Setup",
        )
        self.assertIn("setup details before image", image_item["_neighbor_text"])
        self.assertIn("discussion after image", image_item["_neighbor_text"])

    def test_image_chunk_template_includes_section_and_neighbor_text(self):
        processor = ProcessorMixin()
        chunk = processor._apply_chunk_template(
            "image",
            {
                "img_path": "/tmp/figure_30_1.png",
                "image_caption": "Figure 30.1 Ablation curve",
                "image_footnote": "Synthetic sample",
                "_section_path": "2 Method > 2.1 Setup",
                "_neighbor_text": "setup details before image discussion after image",
            },
            "A line chart comparing model variants.",
        )

        self.assertIn("Section Path: 2 Method > 2.1 Setup", chunk)
        self.assertIn(
            "Neighbor Text: setup details before image discussion after image", chunk
        )
        self.assertIn("A line chart comparing model variants.", chunk)

    def test_section_and_neighbor_helpers_handle_invalid_indices(self):
        content = [{"type": "text", "text": "1 Intro", "text_level": 1}]
        self.assertEqual(extract_section_path_from_content_list(content, -1), "")
        self.assertEqual(extract_neighbor_text_from_content_list(content, 99), "")


if __name__ == "__main__":
    unittest.main()
