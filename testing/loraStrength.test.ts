import test from "node:test";
import assert from "node:assert/strict";
import {
  formatStrength,
  isStrengthDraft,
  normalizeStrength,
  parseStrengthDraft,
} from "../ui/src/components/generate/loraStrength.ts";

test("partial negative drafts are accepted while editing", () => {
  for (const draft of ["", "-", "-0", "-0.", "-.5", ".5", "1", "1.25"]) {
    assert.equal(isStrengthDraft(draft), true, draft);
  }
  for (const draft of ["abc", "- 1", "--1", "1e3", "1,5"]) {
    assert.equal(isStrengthDraft(draft), false, draft);
  }
});

test("partial drafts do not commit a bogus zero", () => {
  assert.equal(parseStrengthDraft("-"), null);
  assert.equal(parseStrengthDraft("-."), null);
  assert.equal(parseStrengthDraft("."), null);
  assert.equal(parseStrengthDraft(""), null);
  assert.equal(parseStrengthDraft(" -0.5 "), -0.5);
});

test("normalization keeps negatives and falls back for incomplete input", () => {
  assert.equal(normalizeStrength("-1.25", 1), -1.25);
  assert.equal(normalizeStrength("-", 1), 1);
  assert.equal(normalizeStrength("", -0.5), -0.5);
});

test("formatting removes floating point drift without changing the value", () => {
  assert.equal(formatStrength(-0.5), "-0.5");
  assert.equal(formatStrength(0.1 + 0.2), "0.3");
  assert.equal(formatStrength(1), "1");
});
