/**
 * RepCompare Public Telemetry Ingest Proxy (Cloudflare Worker — Zero Dependencies)
 *
 * Accepts anonymous comparison traces & flagged issues from `https://charp2.github.io` and commits
 * them into private GitHub repository `charp2/rep-compare-telemetry` using a server-side fine-grained
 * token (`env.GITHUB_TELEMETRY_TOKEN`). Strips client IPs and enforces strict payload validation.
 */

const DEFAULT_REPO = 'charp2/rep-compare-telemetry';
const MAX_BODY_BYTES = 2_400_000; // <= 2.4 MB (trace JSON + two ~250 KB 20-tile storyboards)
const RUN_ID_RE = /^rc_\d{8}_\d{6}_[0-9a-f]{4}$/;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function corsHeaders(origin, allowedOrigin) {
  const allow = !allowedOrigin || allowedOrigin === '*' || origin === allowedOrigin ? (origin || '*') : allowedOrigin;
  return {
    'Access-Control-Allow-Origin': allow,
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
  };
}

function utf8ToBase64(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

async function putGitHub({ repo, path, contentBase64, message, token }) {
  const url = `https://api.github.com/repos/${repo}/contents/${path}`;
  const headers = {
    Accept: 'application/vnd.github+json',
    Authorization: `Bearer ${token}`,
    'Content-Type': 'application/json',
    'User-Agent': 'rep-compare-telemetry-worker/1.0',
    'X-GitHub-Api-Version': '2022-11-28',
  };
  let res = await fetch(url, {
    method: 'PUT',
    headers,
    body: JSON.stringify({ message, content: contentBase64 }),
  });
  if (res.status === 409 || res.status === 422) {
    const existing = await fetch(url, { headers });
    if (existing.ok) {
      const meta = await existing.json();
      if (meta?.sha) {
        res = await fetch(url, {
          method: 'PUT',
          headers,
          body: JSON.stringify({ message, content: contentBase64, sha: meta.sha }),
        });
      }
    }
  }
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`GitHub ${res.status}: ${txt.slice(0, 180)}`);
  }
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get('Origin') || '';
    const headers = corsHeaders(origin, env.ALLOWED_ORIGIN || 'https://charp2.github.io');
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers });
    if (request.method !== 'POST') {
      return Response.json({ ok: false, error: 'Method not allowed' }, { status: 405, headers });
    }
    if (!env.GITHUB_TELEMETRY_TOKEN) {
      return Response.json({ ok: false, error: 'Worker missing GITHUB_TELEMETRY_TOKEN' }, { status: 500, headers });
    }

    const raw = await request.text();
    if (raw.length > MAX_BODY_BYTES) {
      return Response.json({ ok: false, error: 'Payload too large' }, { status: 413, headers });
    }

    let body;
    try { body = JSON.parse(raw); } catch {
      return Response.json({ ok: false, error: 'Invalid JSON' }, { status: 400, headers });
    }

    const { runId, dateKey, trace, flagIndex, storyboards } = body || {};
    if (!RUN_ID_RE.test(runId || '') || !DATE_RE.test(dateKey || '') || !trace || trace.runId !== runId) {
      return Response.json({ ok: false, error: 'Invalid runId/dateKey/trace' }, { status: 400, headers });
    }

    const repo = env.GITHUB_TELEMETRY_REPO || DEFAULT_REPO;
    const baseDir = `runs/${dateKey}`;

    try {
      if (storyboards?.a && typeof storyboards.a === 'string' && storyboards.a.length < 900_000) {
        await putGitHub({
          repo,
          path: `${baseDir}/${runId}_A.jpg`,
          contentBase64: storyboards.a,
          message: `telemetry: storyboard A for ${runId}`,
          token: env.GITHUB_TELEMETRY_TOKEN,
        });
      }
      if (storyboards?.b && typeof storyboards.b === 'string' && storyboards.b.length < 900_000) {
        await putGitHub({
          repo,
          path: `${baseDir}/${runId}_B.jpg`,
          contentBase64: storyboards.b,
          message: `telemetry: storyboard B for ${runId}`,
          token: env.GITHUB_TELEMETRY_TOKEN,
        });
      }
      await putGitHub({
        repo,
        path: `${baseDir}/${runId}.json`,
        contentBase64: utf8ToBase64(JSON.stringify(trace, null, 2)),
        message: trace.flag ? `telemetry(flagged): ${runId}` : `telemetry: ${runId}`,
        token: env.GITHUB_TELEMETRY_TOKEN,
      });
      if (trace.flag && flagIndex) {
        await putGitHub({
          repo,
          path: `flags/${runId}.json`,
          contentBase64: utf8ToBase64(JSON.stringify(flagIndex, null, 2)),
          message: `flag: ${runId}`,
          token: env.GITHUB_TELEMETRY_TOKEN,
        });
      }
      return Response.json({ ok: true, runId }, { status: 200, headers });
    } catch (err) {
      return Response.json({ ok: false, error: err?.message || 'Sync error' }, { status: 502, headers });
    }
  },
};
