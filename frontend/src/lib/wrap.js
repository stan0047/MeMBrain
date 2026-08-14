// Deterministic, DOM-free text measurement for SVG graph nodes.
//
// SVG text can only be wrapped by emitting <tspan> lines, and each line must
// be measured so it never overflows the node. Browsers cannot measure text
// without a canvas, so we use a conservative per-glyph width model tuned to
// Inter-like proportional fonts. Values deliberately overestimate real glyph
// widths so rendered lines never escape the node boundary.
//
// This module has no DOM access, so `node --test` can exercise it directly.

const NARROW = new Set("iljItfrt`'\".,:;|!()[]{}-_/\\+=")
const WIDE = new Set('mwMW@%&#$~^')

// Estimated width of a single glyph in em units.
function charWidthEm(ch) {
  if (ch === ' ') return 0.32
  const code = ch.codePointAt(0)
  if (code > 0x2e7f) return 1.0
  if (NARROW.has(ch)) return 0.42
  if (WIDE.has(ch)) return 0.8
  if (ch >= 'A' && ch <= 'Z') return 0.72
  if (ch >= 'a' && ch <= 'z') return 0.56
  if (ch >= '0' && ch <= '9') return 0.56
  return 0.62
}

// Estimate rendered width in px. `letterSpacing` is an em offset added per
// glyph (the graph title uses 0.04em tracking).
export function estimateTextWidth(text, options = {}) {
  const { fontSize = 10.5, letterSpacing = 0 } = options
  if (text == null) return 0
  let em = 0
  for (const ch of String(text)) {
    em += charWidthEm(ch) + letterSpacing
  }
  return em * fontSize
}

// Greedy word wrap that also hard-breaks words wider than maxWidth. Returns
// at most maxLines lines; when truncation occurs the final line ends with an
// ellipsis. Empty / null input returns [].
export function wrapNodeText(text, maxWidth, maxLines = Infinity, options = {}) {
  const { fontSize = 10.5, letterSpacing = 0 } = options
  if (text == null) return []
  const s = String(text).replace(/\s+/g, ' ').trim()
  if (!s) return []
  const w = (str) => estimateTextWidth(str, { fontSize, letterSpacing })

  const allLines = []
  const words = s.split(' ')
  let cur = ''

  const pushLine = (line) => {
    if (line) allLines.push(line)
  }

  for (const word of words) {
    let piece = word
    while (piece && w(piece) > maxWidth) {
      let prefix = ''
      for (const ch of piece) {
        if (w(prefix + ch) <= maxWidth) prefix += ch
        else break
      }
      if (!prefix) prefix = piece[0]
      const candidate = cur ? `${cur} ${prefix}` : prefix
      if (candidate && w(candidate) <= maxWidth) {
        pushLine(candidate)
        cur = ''
      } else {
        pushLine(prefix)
        cur = ''
      }
      piece = piece.slice(prefix.length)
    }
    if (!piece) continue
    const candidate = cur ? `${cur} ${piece}` : piece
    if (w(candidate) <= maxWidth) {
      cur = candidate
    } else {
      pushLine(cur)
      cur = piece
    }
  }
  pushLine(cur)

  if (allLines.length <= maxLines) return allLines

  const kept = allLines.slice(0, maxLines - 1)
  const ell = '…'
  const ellW = w(ell)
  let tail = allLines[maxLines - 1]
  while (tail && w(tail) > maxWidth - ellW) {
    tail = tail.slice(0, -1)
  }
  return [...kept, `${tail}${ell}`]
}
