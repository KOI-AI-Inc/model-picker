/** Small validation helpers. Kept equivalent in behaviour to python/src/model_picker/_util.py. */

/** Sanity bound; also keeps every cost calculation finite. */
export const MAX_PRICE = 1_000_000;
const PRICE = /^[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?$/;
const DIGITS = /^[0-9]{1,6}$/;

/**
 * v as an integer if it is a whole number in the JSON-safe range, else null.
 * 3.0 counts (JSON does not distinguish it from 3); true, "3" and NaN do not.
 */
export function asInt(v: unknown): number | null {
  return typeof v === "number" && Number.isSafeInteger(v) ? v + 0 : null; // + 0 turns -0 into 0
}

/** A finite number. */
export function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

export function asciiStrip(s: string): string {
  return s.replace(/^[ \t\n\r\f\v]+|[ \t\n\r\f\v]+$/g, "");
}

export function isBlank(s: string): boolean {
  return asciiStrip(s) === "";
}

/** The first `limit` UTF-16 code units of s. */
export function clip(s: string, limit: number): string {
  return s.length > limit ? s.slice(0, limit) : s;
}

/** '3' or '03' -> 3. ASCII digits only. */
export function digitsToInt(s: string): number | null {
  return DIGITS.test(s) ? Number.parseInt(s, 10) : null;
}

/** A price as a number in [0, MAX_PRICE], or null. Accepts numbers and plain decimal strings. */
export function toPrice(v: unknown): number | null {
  let n: unknown = v;
  if (typeof n === "string") {
    const s = asciiStrip(n);
    if (!PRICE.test(s)) return null;
    n = Number(s);
  }
  return isNum(n) && n >= 0 && n <= MAX_PRICE ? n + 0 : null;
}

/** Own-property lookup, so keys like "constructor" never match inherited members. */
export function own<T>(obj: Record<string, T>, key: string): T | undefined {
  return Object.hasOwn(obj, key) ? obj[key] : undefined;
}
