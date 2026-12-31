/** Minimal HTTP JSON client with a hard deadline (AbortSignal) and a size cap. */

export async function requestJson(
  url: string,
  opts: { headers?: Record<string, string>; body?: unknown; timeoutMs: number; maxBytes: number },
): Promise<any> {
  const hasBody = opts.body !== undefined;
  const res = await fetch(url, {
    method: hasBody ? "POST" : "GET",
    headers: { "User-Agent": "model-picker", ...(hasBody ? { "Content-Type": "application/json" } : {}), ...opts.headers },
    body: hasBody ? JSON.stringify(opts.body) : undefined,
    signal: AbortSignal.timeout(opts.timeoutMs),
  });
  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    throw new Error(`HTTP ${res.status}`);
  }
  const chunks: Uint8Array[] = [];
  let size = 0;
  const reader = res.body?.getReader();
  if (reader) {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > opts.maxBytes) {
        await reader.cancel().catch(() => {});
        throw new Error(`response larger than ${opts.maxBytes} bytes`);
      }
      chunks.push(value);
    }
  }
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}
