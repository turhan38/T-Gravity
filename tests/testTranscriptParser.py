# Unit tests for TranscriptParser
import json
import tempfile
import unittest
from pathlib import Path

from src.transcriptParser import LOCAL_REPLY_END, LOCAL_REPLY_MARKER, LOCAL_REPLY_START, TranscriptParser


class TestTranscriptParser(unittest.TestCase):
    """Tests parsing Antigravity transcript.jsonl into Ollama chat history."""

    def testParseRealFormatTranscript(self) -> None:
        parser = TranscriptParser()
        records = [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\nHow is the project?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\ntime\n</ADDITIONAL_METADATA>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "content": "The project looks healthy.",
            },
            {
                "step_index": 2,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\n!local on\n</USER_REQUEST>",
            },
            {
                "step_index": 3,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\n!local summarize src folder\n</USER_REQUEST>",
            },
            {
                "step_index": 4,
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_MARKER}\nSummary here.",
            },
            {
                "step_index": 5,
                "type": "SYSTEM_MESSAGE",
                "content": "Ordinary system notice should be ignored",
            },
            {
                "step_index": 6,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\n!cloud what is the next step?\n</USER_REQUEST>",
            },
        ]

        with tempfile.TemporaryDirectory() as tempDir:
            transcriptPath = Path(tempDir) / "transcript.jsonl"
            lines = [json.dumps(item, ensure_ascii=False) for item in records]
            lines.insert(2, "{corrupted line")
            transcriptPath.write_text("\n".join(lines), encoding="utf-8")

            messages = parser.parseTranscript(str(transcriptPath))

        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "How is the project?"},
                {"role": "assistant", "content": "The project looks healthy."},
                {"role": "user", "content": "summarize src folder"},
                {"role": "assistant", "content": "Summary here."},
                {"role": "user", "content": "what is the next step?"},
            ],
        )

    def testTruncatesLongMessageAndLimitsCount(self) -> None:
        parser = TranscriptParser()
        with tempfile.TemporaryDirectory() as tempDir:
            transcriptPath = Path(tempDir) / "transcript.jsonl"
            rows = []
            for index in range(5):
                rows.append(
                    json.dumps(
                        {
                            "type": "USER_INPUT",
                            "content": f"<USER_REQUEST>\nMessage {index} " + ("x" * 200) + "\n</USER_REQUEST>",
                        }
                    )
                )
            transcriptPath.write_text("\n".join(rows), encoding="utf-8")

            messages = parser.parseTranscript(str(transcriptPath), maxMessages=2, maxCharsPerMessage=50)

        self.assertEqual(len(messages), 2)
        self.assertTrue(messages[0]["content"].startswith("Message 3"))
        self.assertLessEqual(len(messages[0]["content"]), 50)
        self.assertTrue(messages[1]["content"].endswith("[truncated]"))

    def testMissingFileReturnsEmptyList(self) -> None:
        parser = TranscriptParser()
        self.assertEqual(parser.parseTranscript("C:/missing/file/transcript.jsonl"), [])

    def testSanitizesPoisonedLegacySystemMessagesAndIsolatesMarkers(self) -> None:
        parser = TranscriptParser()
        poisonedLegacy = (
            "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n"
            "<SYSTEM_MESSAGE>\n"
            "The following system message was injected by a PreInvocation hook:\n"
            "🤖 **T-Gravity Local Response (`qwen2.5-coder:7b` · 0 Cloud Quota)**\n"
            f"{LOCAL_REPLY_MARKER}\n\n"
            "Clean prose answer only.\n\n"
            "---\n"
            "**🛠️ Local Tools Used:**\n"
            "- 📖 Read app.py\n"
            "**📝 Modified Files:**\n"
            "```diff\n+fake\n```\n"
            "</SYSTEM_MESSAGE>"
        )
        cleanMarked = (
            "🤖 **T-Gravity Local Response (`qwen2.5-coder:7b` · 0 Cloud Quota)**\n"
            f"{LOCAL_REPLY_MARKER}\n"
            f"{LOCAL_REPLY_START}\n"
            "Exact clean answer.\n"
            f"{LOCAL_REPLY_END}\n\n"
            "---\n**🛠️ Local Tools Used:**\n- ✏️ Updated app.py\n"
        )

        with tempfile.TemporaryDirectory() as tempDir:
            transcriptPath = Path(tempDir) / "transcript.jsonl"
            transcriptPath.write_text(
                "\n".join(
                    [
                        json.dumps({"type": "USER_INPUT", "content": "<USER_REQUEST>\nFirst question\n</USER_REQUEST>"}, ensure_ascii=False),
                        json.dumps({"type": "SYSTEM_MESSAGE", "content": poisonedLegacy}, ensure_ascii=False),
                        json.dumps({"type": "USER_INPUT", "content": "<USER_REQUEST>\nSecond question\n</USER_REQUEST>"}, ensure_ascii=False),
                        json.dumps({"type": "SYSTEM_MESSAGE", "content": cleanMarked}, ensure_ascii=False),
                    ]
                ),
                encoding="utf-8",
            )
            messages = parser.parseTranscript(str(transcriptPath))

        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "Clean prose answer only."},
                {"role": "user", "content": "Second question"},
                {"role": "assistant", "content": "Exact clean answer."},
            ],
        )

    def testCollapsesConsecutiveAssistantTurnsAndDropsLowValueReplies(self) -> None:
        parser = TranscriptParser()
        records = [
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\nLeading orphan reply.\n{LOCAL_REPLY_END}",
            },
            {"type": "USER_INPUT", "content": "<USER_REQUEST>\nFix calc.py\n</USER_REQUEST>"},
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\n⚠️ Model boş bir yanıt döndürdü.\n{LOCAL_REPLY_END}",
            },
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\nFirst draft reply.\n{LOCAL_REPLY_END}",
            },
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\nSecond duplicate reply.\n{LOCAL_REPLY_END}",
            },
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\nLatest assistant reply.\n{LOCAL_REPLY_END}",
            },
            {"type": "USER_INPUT", "content": "<USER_REQUEST>\nNext prompt\n</USER_REQUEST>"},
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\n⚠️ The local model returned an empty response.\n{LOCAL_REPLY_END}",
            },
            {"type": "USER_INPUT", "content": "<USER_REQUEST>\nFinal prompt\n</USER_REQUEST>"},
            {
                "type": "SYSTEM_MESSAGE",
                "content": f"{LOCAL_REPLY_START}\nFinal answer.\n{LOCAL_REPLY_END}",
            },
        ]

        with tempfile.TemporaryDirectory() as tempDir:
            transcriptPath = Path(tempDir) / "transcript.jsonl"
            transcriptPath.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in records),
                encoding="utf-8",
            )
            fullMessages = parser.parseTranscript(str(transcriptPath), maxMessages=20)
            slicedMessages = parser.parseTranscript(str(transcriptPath), maxMessages=3)

        self.assertEqual(
            fullMessages,
            [
                {"role": "user", "content": "Fix calc.py"},
                {"role": "assistant", "content": "Latest assistant reply."},
                {"role": "user", "content": "Next prompt"},
                {"role": "user", "content": "Final prompt"},
                {"role": "assistant", "content": "Final answer."},
            ],
        )
        # Slicing last 3 from fullMessages starts on assistant ("Next prompt" is at -3, wait: -3 is Next prompt user, -2 Final prompt, -1 Final answer -> let's also test maxMessages=4 which lands on assistant)
        with tempfile.TemporaryDirectory() as tempDir2:
            transcriptPath2 = Path(tempDir2) / "transcript2.jsonl"
            transcriptPath2.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in records),
                encoding="utf-8",
            )
            slicedFour = parser.parseTranscript(str(transcriptPath2), maxMessages=4)

        self.assertEqual(slicedFour[0]["role"], "user")
        self.assertEqual(
            slicedFour,
            [
                {"role": "user", "content": "Next prompt"},
                {"role": "user", "content": "Final prompt"},
                {"role": "assistant", "content": "Final answer."},
            ],
        )
        self.assertEqual(len(slicedMessages), 3)


if __name__ == "__main__":
    unittest.main()
