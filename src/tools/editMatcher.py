# Resilient 5-stage editFile matcher, line-range replacer, and boundary overlap deduplicator
import ast
import difflib
import re
from typing import Optional

COPIED_LINE_NUM_PATTERN = re.compile(r"^\s*(\d+):(?: (.*)|$)")


class EditMatcher:
    """Applies targeted file edits resiliently across whitespace, indent, fuzzy, and line-range modes."""

    def stripCopiedLineNumbers(self, text: str) -> str:
        """Strips sequential 'N: ' prefixes accidentally copied from readFile output."""
        if not text:
            return text
        rawLines = text.splitlines(keepends=True)
        parsedNums: list[int] = []
        strippedLines: list[str] = []

        for rawLine in rawLines:
            bodyNoEnd = rawLine.rstrip("\r\n")
            lineEnding = rawLine[len(bodyNoEnd) :]
            if not bodyNoEnd.strip():
                strippedLines.append(lineEnding)
                continue
            match = COPIED_LINE_NUM_PATTERN.match(bodyNoEnd)
            if not match:
                return text
            parsedNums.append(int(match.group(1)))
            strippedBody = match.group(2) if match.group(2) is not None else ""
            strippedLines.append(strippedBody + lineEnding)

        if len(parsedNums) < 2:
            return text
        for idx in range(1, len(parsedNums)):
            if parsedNums[idx] != parsedNums[idx - 1] + 1:
                return text

        return "".join(strippedLines)

    def unescapeDoubleEscapedText(self, text: str) -> str:
        """Restores real newlines/tabs when a model double-escapes '\\n' inside tool arguments."""
        if not text or "\\n" not in text:
            return text
        if "\n" not in text and text.count("\\n") >= 2:
            unescaped = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
            if '\\"' in unescaped and '"' not in unescaped:
                unescaped = unescaped.replace('\\"', '"')
            if "\\'" in unescaped and "'" not in unescaped:
                unescaped = unescaped.replace("\\'", "'")
            return unescaped
        if re.search(r"(?::|\))\s*\\n[ \t]{2,}", text):
            return re.sub(r"\\r\\n|\\n(?=[ \t]*[\w#@'\"(\[])", "\n", text)
        return text

    def reindentReplacementBlock(
        self,
        oldMatchedLines: list[str],
        targetLines: list[str],
        replacementStr: str,
    ) -> str:
        """Aligns a replacement block's base indentation to match the matched lines in the file."""
        realBaseIndent = ""
        for oldLine in oldMatchedLines:
            if oldLine.strip():
                realBaseIndent = oldLine[: len(oldLine) - len(oldLine.lstrip(" \t"))]
                break

        targetBaseIndent = ""
        for tgtLine in targetLines:
            if tgtLine.strip():
                targetBaseIndent = tgtLine[: len(tgtLine) - len(tgtLine.lstrip(" \t"))]
                break

        repLines = replacementStr.splitlines(keepends=True)
        nonEmptyRep = [line for line in repLines if line.strip()]
        if not nonEmptyRep:
            return replacementStr

        if targetBaseIndent and all(line.startswith(targetBaseIndent) for line in nonEmptyRep):
            stripCount = len(targetBaseIndent)
        else:
            stripCount = min(len(line) - len(line.lstrip(" \t")) for line in nonEmptyRep)

        reindented: list[str] = []
        for repLine in repLines:
            if repLine.strip():
                reindented.append(realBaseIndent + repLine[stripCount:])
            else:
                reindented.append(repLine)
        return "".join(reindented)

    def _isBlockHeaderLine(self, strippedLine: str) -> bool:
        """Checks whether a stripped Python line starts a compound header that should never repeat back-to-back."""
        if not strippedLine or not strippedLine.endswith(":"):
            return False
        return strippedLine.startswith(
            (
                "if ",
                "elif ",
                "else:",
                "def ",
                "async def ",
                "class ",
                "for ",
                "while ",
                "try:",
                "except",
                "finally:",
                "with ",
            )
        )

    def dedupeBoundaryOverlap(
        self,
        prefixLines: list[str],
        replacementBlock: str,
        suffixLines: list[str],
        isPython: bool = False,
    ) -> str:
        """Eliminates accidental duplicate prefix/suffix boundary lines when a model includes context lines in replacement."""
        rawMerged = "".join(prefixLines) + replacementBlock + "".join(suffixLines)
        repLines = replacementBlock.splitlines(keepends=True)
        if not repLines:
            return rawMerged

        adjPrefix = list(prefixLines)
        adjSuffix = list(suffixLines)
        changed = False

        maxPrefixOverlap = min(8, len(adjPrefix), len(repLines))
        for k in range(maxPrefixOverlap, 0, -1):
            prefTail = [line.strip() for line in adjPrefix[-k:]]
            repHead = [line.strip() for line in repLines[:k]]
            if prefTail != repHead or not any(prefTail):
                continue
            if k >= 2 or self._isBlockHeaderLine(prefTail[0]):
                adjPrefix = adjPrefix[:-k]
                changed = True
                break

        maxSuffixOverlap = min(6, len(repLines), len(adjSuffix))
        for m in range(maxSuffixOverlap, 0, -1):
            repTail = [line.strip() for line in repLines[-m:]]
            suffHead = [line.strip() for line in adjSuffix[:m]]
            if repTail != suffHead or not any(repTail):
                continue
            if m >= 2 or self._isBlockHeaderLine(repTail[0]):
                adjSuffix = adjSuffix[m:]
                changed = True
                break

        if not changed:
            return rawMerged

        dedupedMerged = "".join(adjPrefix) + replacementBlock + "".join(adjSuffix)
        if isPython:
            try:
                ast.parse(dedupedMerged)
                return dedupedMerged
            except SyntaxError:
                return rawMerged
        return dedupedMerged

    def replaceByLineRange(
        self,
        oldContent: str,
        startLine: int,
        endLine: int,
        replacementStr: str,
        isPython: bool = False,
    ) -> Optional[str]:
        """Replaces an inclusive 1-based line range [startLine..endLine] while preserving indentation and newlines."""
        oldLines = oldContent.splitlines(keepends=True)
        totalLines = len(oldLines)
        if totalLines == 0 or startLine < 1 or endLine < startLine or startLine > totalLines:
            return None

        clampedEnd = min(endLine, totalLines)
        startIdx = startLine - 1
        endIdx = clampedEnd

        replacedSlice = oldLines[startIdx:endIdx]
        lastReplacedLine = replacedSlice[-1]
        trailingNewline = (
            "\r\n" if lastReplacedLine.endswith("\r\n") else ("\n" if lastReplacedLine.endswith("\n") else "")
        )

        def buildCandidate(blockText: str) -> str:
            finalBlock = blockText
            if trailingNewline and finalBlock and not finalBlock.endswith(("\n", "\r")):
                finalBlock = finalBlock + trailingNewline
            return self.dedupeBoundaryOverlap(
                oldLines[:startIdx],
                finalBlock,
                oldLines[endIdx:],
                isPython=isPython,
            )

        realBaseIndent = ""
        for oldLine in replacedSlice:
            if oldLine.strip():
                realBaseIndent = oldLine[: len(oldLine) - len(oldLine.lstrip(" \t"))]
                break

        repNonEmpty = [line for line in replacementStr.splitlines() if line.strip()]
        repMinIndent = (
            min(len(line) - len(line.lstrip(" \t")) for line in repNonEmpty)
            if repNonEmpty
            else 0
        )

        rawCandidate = buildCandidate(replacementStr)
        if realBaseIndent and repNonEmpty and repMinIndent == 0:
            reindentedBlock = self.reindentReplacementBlock(replacedSlice, [""], replacementStr)
            reindentedCandidate = buildCandidate(reindentedBlock)
            if isPython:
                try:
                    ast.parse(reindentedCandidate)
                    return reindentedCandidate
                except SyntaxError:
                    try:
                        ast.parse(rawCandidate)
                        return rawCandidate
                    except SyntaxError:
                        return reindentedCandidate
            return reindentedCandidate

        return rawCandidate

    def replaceWithNormalizedFallback(
        self,
        oldContent: str,
        targetStr: str,
        replacementStr: str,
        isPython: bool = False,
    ) -> Optional[str]:
        """Matches a unique block via staged fallbacks: trailing ws, indent, collapsed ws/blank lines, or high-confidence fuzzy."""
        oldLines = oldContent.splitlines(keepends=True)
        targetLines = targetStr.splitlines()
        if not targetLines or len(targetLines) > len(oldLines) + 2:
            return None

        def applyWindowMatch(startIdx: int, endIdx: int, reindent: bool) -> str:
            lastReplacedLine = oldLines[endIdx - 1]
            trailingNewline = (
                "\r\n" if lastReplacedLine.endswith("\r\n") else ("\n" if lastReplacedLine.endswith("\n") else "")
            )
            replacementBlock = (
                self.reindentReplacementBlock(oldLines[startIdx:endIdx], targetLines, replacementStr)
                if reindent
                else replacementStr
            )
            if trailingNewline and replacementBlock and not replacementBlock.endswith(("\n", "\r")):
                replacementBlock = replacementBlock + trailingNewline
            return self.dedupeBoundaryOverlap(
                oldLines[:startIdx],
                replacementBlock,
                oldLines[endIdx:],
                isPython=isPython,
            )

        blockLen = len(targetLines)
        if blockLen <= len(oldLines):
            # Stage 1: trailing-whitespace & CRLF-insensitive exact lines
            normalizedTarget = [line.rstrip() for line in targetLines]
            normalizedOld = [line.rstrip("\r\n").rstrip() for line in oldLines]
            matchIndices = [
                startIdx
                for startIdx in range(len(normalizedOld) - blockLen + 1)
                if normalizedOld[startIdx : startIdx + blockLen] == normalizedTarget
            ]
            if len(matchIndices) == 1:
                idx = matchIndices[0]
                return applyWindowMatch(idx, idx + blockLen, reindent=False)

            # Stage 2: leading-indentation-insensitive exact lines
            if blockLen >= 2 or len(targetLines[0].strip()) >= 12:
                strippedTarget = [line.strip() for line in targetLines]
                strippedOld = [line.strip() for line in oldLines]
                stripMatches = [
                    startIdx
                    for startIdx in range(len(strippedOld) - blockLen + 1)
                    if strippedOld[startIdx : startIdx + blockLen] == strippedTarget
                ]
                if len(stripMatches) == 1:
                    idx = stripMatches[0]
                    return applyWindowMatch(idx, idx + blockLen, reindent=True)

        # Stage 3: whitespace-collapsed & blank-line-tolerant unique match
        compactTarget = [" ".join(line.split()) for line in targetLines if line.strip()]
        if len(compactTarget) >= 2 or (len(compactTarget) == 1 and len(compactTarget[0]) >= 16):
            oldNonEmpty: list[tuple[int, str]] = [
                (idx, " ".join(line.split()))
                for idx, line in enumerate(oldLines)
                if line.strip()
            ]
            compactLen = len(compactTarget)
            compactMatches: list[tuple[int, int]] = []
            for pos in range(len(oldNonEmpty) - compactLen + 1):
                if [oldNonEmpty[pos + offset][1] for offset in range(compactLen)] == compactTarget:
                    startLineIdx = oldNonEmpty[pos][0]
                    endLineIdx = oldNonEmpty[pos + compactLen - 1][0] + 1
                    compactMatches.append((startLineIdx, endLineIdx))
            if len(compactMatches) == 1:
                startIdx, endIdx = compactMatches[0]
                return applyWindowMatch(startIdx, endIdx, reindent=True)

        # Stage 4: high-confidence unique fuzzy block match
        nonEmptyTarget = [line.strip() for line in targetLines if line.strip()]
        targetJoined = "\n".join(nonEmptyTarget)
        if len(nonEmptyTarget) >= 2 and len(targetJoined) >= 25:
            strippedOld = [line.strip() for line in oldLines]
            firstAnchor = nonEmptyTarget[0]
            lastAnchor = nonEmptyTarget[-1]

            minWin = max(2, blockLen - 2)
            maxWin = min(len(oldLines), blockLen + 2)
            scoredCandidates: list[tuple[float, int, int]] = []

            for startIdx in range(len(oldLines)):
                if not strippedOld[startIdx]:
                    continue
                firstSim = difflib.SequenceMatcher(None, firstAnchor, strippedOld[startIdx]).ratio()
                if firstSim < 0.45:
                    continue

                for winSize in range(minWin, maxWin + 1):
                    endIdx = startIdx + winSize
                    if endIdx > len(oldLines):
                        break
                    winNonEmpty = [line for line in strippedOld[startIdx:endIdx] if line]
                    if len(winNonEmpty) < 2:
                        continue
                    lastSim = difflib.SequenceMatcher(None, lastAnchor, winNonEmpty[-1]).ratio()
                    winJoined = "\n".join(winNonEmpty)
                    overallSim = difflib.SequenceMatcher(None, targetJoined, winJoined).ratio()
                    if overallSim >= 0.84 and ((firstSim >= 0.55 and lastSim >= 0.55) or overallSim >= 0.90):
                        tightEnd = endIdx
                        while tightEnd > startIdx + 1 and not strippedOld[tightEnd - 1]:
                            tightEnd -= 1
                        scoredCandidates.append((overallSim, startIdx, tightEnd))

            if scoredCandidates:
                scoredCandidates.sort(key=lambda item: item[0], reverse=True)
                bestScore, bestStart, bestEnd = scoredCandidates[0]
                secondBestNonOverlap = 0.0
                for candScore, candStart, candEnd in scoredCandidates[1:]:
                    if candEnd <= bestStart or candStart >= bestEnd:
                        secondBestNonOverlap = candScore
                        break
                if bestScore >= 0.84 and (bestScore - secondBestNonOverlap) >= 0.08:
                    return applyWindowMatch(bestStart, bestEnd, reindent=True)

        return None

    def reindentMultiLineReplacement(
        self,
        oldContent: str,
        targetStr: str,
        replacementStr: str,
    ) -> str:
        """Indents subsequent lines when a mid-line single-line target is replaced by multiple lines."""
        if "\n" not in replacementStr or oldContent.count(targetStr) != 1 or targetStr.startswith((" ", "\t")):
            return replacementStr

        matchPos = oldContent.find(targetStr)
        lineStart = oldContent.rfind("\n", 0, matchPos) + 1
        indentPrefix = oldContent[lineStart:matchPos]
        if not indentPrefix or indentPrefix.strip() != "":
            return replacementStr

        repLines = replacementStr.splitlines(keepends=True)
        if len(repLines) < 2:
            return replacementStr
        if any(line.strip() and line.startswith(indentPrefix) for line in repLines[1:]):
            return replacementStr

        adjustedTail: list[str] = []
        for tailLine in repLines[1:]:
            if tailLine.strip():
                adjustedTail.append(indentPrefix + tailLine)
            else:
                adjustedTail.append(tailLine)
        return "".join([repLines[0]] + adjustedTail)

    def buildClosestSnippetHint(self, oldContent: str, targetStr: str) -> tuple[str, int, int]:
        """Finds and formats numbered lines nearest to an unmatched editFile target snippet."""
        oldLines = oldContent.splitlines()
        if not oldLines:
            return ("(File is empty)", 1, 1)

        anchor = next((line.strip() for line in targetStr.splitlines() if line.strip()), "")
        if not anchor:
            endLine = min(len(oldLines), 20)
            snippet = "\n".join(f"{idx}: {oldLines[idx - 1]}" for idx in range(1, endLine + 1))
            return (snippet, 1, endLine)

        bestIdx = -1
        strippedOld = [line.strip() for line in oldLines]
        for idx, strippedLine in enumerate(strippedOld):
            if strippedLine == anchor or anchor in strippedLine:
                bestIdx = idx
                break

        if bestIdx == -1:
            close = difflib.get_close_matches(anchor, strippedOld, n=1, cutoff=0.45)
            if close:
                bestIdx = strippedOld.index(close[0])

        if bestIdx == -1:
            startLine = 1
            endLine = min(len(oldLines), 20)
        else:
            oneBased = bestIdx + 1
            startLine = max(1, oneBased - 3)
            endLine = min(len(oldLines), oneBased + 12)

        snippet = "\n".join(f"{idx}: {oldLines[idx - 1]}" for idx in range(startLine, endLine + 1))
        return (snippet, startLine, endLine)
