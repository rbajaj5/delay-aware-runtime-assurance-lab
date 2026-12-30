// Optional cross-check with the pinned TypeScript proposal, not an npm package.
import assert from "node:assert/strict";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { validate } from "./.cache/harbor/atif-ffb6ee72272a7b4e3e63b5cd966f34f626a610be/sdks/typescript/src/validate/index.ts";

const root = process.argv[2] ?? fileURLToPath(new URL(".", import.meta.url));
const path = (file) => resolve(root, file);
const chunkBytes = 127;
async function* chunks(bytes) {
  for (let i = 0; i < bytes.length; i += chunkBytes) {
    yield bytes.subarray(i, i + chunkBytes);
  }
}

async function check(bytes) {
  const findings = await validate(chunks(bytes));
  assert.deepEqual(findings, await validate(bytes));
  return findings.map(({ rule_id, severity, line }) => ({ rule_id, severity, line }));
}

const files = {};
for (const dir of ["traces", "evidence"]) {
  for (const name of readdirSync(path(dir)).sort()) {
    if (!name.endsWith(".jsonl")) continue;
    const key = dir + "/" + name;
    files[key] = await check(readFileSync(path(key)));
  }
}

// Challenge format validation alone, before our destination-aware audit.
const rows = readFileSync(path("traces/q07-timeout.atif-e.jsonl"), "utf8")
  .trim().split(/\r?\n/);
const call = JSON.parse(rows.at(-4)).event.step.actions[0];
assert.equal(call.name, "publish_snapshot");
assert.equal(JSON.parse(rows.at(-1)).extension.data.action_id, call.action_id);
const encode = (lines) => Buffer.from(lines.join("\n") + "\n");
const controls = {
  missingDestination: await check(encode(rows.slice(0, -1))),
  replayedEvent: await check(encode([...rows, rows.at(-4)])),
  malformedJson: await check(encode([...rows, "{"])),
};
assert.equal(Object.keys(files).length, 16);
assert(controls.malformedJson.some((f) => f.rule_id === "invalid-json"));
const report = {
  revision: "ffb6ee72272a7b4e3e63b5cd966f34f626a610be",
  node: process.versions.node, chunkBytes, matchedWholeBuffer: true, files, controls,
};
writeFileSync(path("evidence/typescript.json"), JSON.stringify(report, null, 2) + "\n");
console.log(Object.keys(files).length, "files, findings:", Object.values(files).flat().length);
console.log(controls);
assert(Object.values(files).every((items) => items.length === 0));
