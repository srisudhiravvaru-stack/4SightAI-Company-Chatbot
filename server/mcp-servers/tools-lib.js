// Plain functions behind the demo MCP server (no dependencies, easy to test).

/** Current date, weekday and time in an IANA timezone, e.g. "Asia/Kolkata". */
export function currentTime(timezone = "Asia/Kolkata", now = new Date()) {
  const tz = String(timezone || "Asia/Kolkata").trim();
  try {
    const full = new Intl.DateTimeFormat("en-GB", {
      timeZone: tz,
      dateStyle: "full",
      timeStyle: "long",
    }).format(now);
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: tz,
      weekday: "long",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }).formatToParts(now);
    const get = (type) => parts.find((p) => p.type === type)?.value ?? "";
    return `${full} (${tz}). Weekday: ${get("weekday")}. 24-hour time: ${get("hour")}:${get("minute")}.`;
  } catch {
    throw new Error(
      `Unknown timezone "${tz}". Use an IANA name such as Asia/Kolkata, Europe/London or America/New_York.`
    );
  }
}

/**
 * Safe arithmetic: numbers, + - * / % ^ and parentheses. Nothing else is evaluated,
 * so there is no code execution. Commas inside numbers (14,999) are ignored.
 */
export function calculate(expression) {
  const src = String(expression ?? "").replace(/,/g, "").trim();
  if (!src) throw new Error("Empty expression.");
  if (src.length > 200) throw new Error("Expression is too long.");

  const tokens = [];
  const re = /\s*(?:(\d+(?:\.\d+)?|\.\d+)|([-+*/%^()]))/y;
  let pos = 0;
  while (pos < src.length) {
    re.lastIndex = pos;
    const m = re.exec(src);
    if (!m) {
      if (/^\s*$/.test(src.slice(pos))) break;
      throw new Error(`Unsupported character near "${src.slice(pos, pos + 10).trim()}". Use numbers and + - * / % ^ ( ) only.`);
    }
    tokens.push(m[1] !== undefined ? { n: Number(m[1]) } : { op: m[2] });
    pos = re.lastIndex;
  }

  let i = 0;
  const peek = () => tokens[i];
  const eat = (op) => (peek()?.op === op ? (i++, true) : false);

  function expr() {
    let v = term();
    for (;;) {
      if (eat("+")) v += term();
      else if (eat("-")) v -= term();
      else return v;
    }
  }
  function term() {
    let v = unary();
    for (;;) {
      if (eat("*")) v *= unary();
      else if (eat("/")) {
        const d = unary();
        if (d === 0) throw new Error("Division by zero.");
        v /= d;
      } else if (eat("%")) {
        const d = unary();
        if (d === 0) throw new Error("Division by zero.");
        v %= d;
      } else return v;
    }
  }
  function unary() {
    if (eat("-")) return -unary();
    if (eat("+")) return unary();
    return power();
  }
  function power() {
    const base = primary();
    return eat("^") ? Math.pow(base, unary()) : base; // right-associative
  }
  function primary() {
    const t = peek();
    if (t && "n" in t) {
      i++;
      return t.n;
    }
    if (eat("(")) {
      const v = expr();
      if (!eat(")")) throw new Error("Missing closing parenthesis.");
      return v;
    }
    throw new Error("Incomplete expression.");
  }

  const result = expr();
  if (i < tokens.length) throw new Error("Unexpected input after the expression.");
  if (!Number.isFinite(result)) throw new Error("The result is not a finite number.");
  const shown = Number.isInteger(result) ? String(result) : String(Number(result.toPrecision(12)));
  return `${src} = ${shown}`;
}
