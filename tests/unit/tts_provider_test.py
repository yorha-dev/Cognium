from backend.app.providers.tts.tts_provider import markdown_to_tts


def test_markdown_to_tts_removes_images_before_links():
    text = markdown_to_tts("![caption](image.png) and [link](https://example.com)")

    assert text == "caption and link"


def test_markdown_to_tts_removes_common_markup():
    text = markdown_to_tts(
        "# Title\n"
        "- item\n"
        "1. ordered\n"
        "> quote\n"
        "**bold** _italic_ `code`\n"
        "```python\nprint('hello')\n```"
    )

    assert "Title" in text
    assert "item" in text
    assert "ordered" in text
    assert "quote" in text
    assert "bold" in text
    assert "italic" in text
    assert "code" in text
    assert "print('hello')" in text
    assert "#" not in text
    assert "`" not in text
    assert "```" not in text
