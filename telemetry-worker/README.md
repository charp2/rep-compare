# RepCompare Telemetry Worker (Public Traction Mode)

RepCompare logs every comparison automatically to an on-device IndexedDB flight recorder (`rc_telemetry_db`).

For **personal / founder testing**, zero server infrastructure is required: paste a fine-grained GitHub Personal Access Token scoped **only** to `charp2/rep-compare-telemetry` (`Contents: Read and write`) once inside RepCompare's **Flag / Telemetry** sheet, and every comparison + flagged run streams directly to the private repository.

Once RepCompare gets **public anonymous traffic** (users without a GitHub token), deploy [`worker.js`](./worker.js) as a free Cloudflare Worker:

1. Create a Cloudflare Worker from `worker.js`.
2. Add secret `GITHUB_TELEMETRY_TOKEN` (fine-grained PAT with `Contents: Read and write` on `charp2/rep-compare-telemetry` only).
3. Optional vars:
   - `GITHUB_TELEMETRY_REPO` (defaults to `charp2/rep-compare-telemetry`)
   - `ALLOWED_ORIGIN` (defaults to `https://charp2.github.io`)
4. Set `DEFAULT_TELEMETRY_ENDPOINT` in [`../telemetry.js`](../telemetry.js) to your Worker URL.
