import { useCallback, useEffect, useState } from "react";

/** The server's own explanation when there is one: a string, or a list of field errors. */
function explain(body: unknown, fallback: string): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(explain(body, `${response.status} ${response.statusText}`));
  return body as T;
}

export const get = <T,>(path: string) => request<T>(path);
export const post = <T,>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

/** Fetch once, or repeatedly when `every` (ms) is given.  A null path fetches nothing. */
export function useFetch<T>(path: string | null, every?: number) {
  const [result, setResult] = useState<{ path: string; data?: T; error?: string }>();
  const load = useCallback(async () => {
    if (!path) return;
    try {
      setResult({ path, data: await get<T>(path) });
    } catch (error) {
      setResult({ path, error: (error as Error).message });
    }
  }, [path]);
  useEffect(() => {
    void load();
    if (!every) return;
    const timer = setInterval(load, every);
    return () => clearInterval(timer);
  }, [load, every]);
  const current = result?.path === path ? result : undefined; // never show another path's data
  return { data: current?.data, error: current?.error, reload: load };
}
