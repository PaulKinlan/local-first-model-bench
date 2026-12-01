export type TokenType =
  | 'plain'
  | 'kw'
  | 'str'
  | 'cm'
  | 'num'
  | 'fn'
  | 'tag'
  | 'attr'
  | 'key'
  | 'hdr'
  | 'ok'
  | 'deny';

export interface HighlightToken {
  type: TokenType;
  value: string;
}

export type HighlightLanguage = 'auto' | 'wgsl' | 'js' | 'json' | 'plain';

export interface HighlightTargetElement {
  textContent: string | null;
  dataset?: Record<string, string | undefined>;
  ownerDocument: {
    createDocumentFragment(): unknown;
    createTextNode(text: string): unknown;
    createElement(tag: string): { className: string; textContent: string | null };
  };
  replaceChildren(...nodes: unknown[]): void;
}

export function detectLanguage(source: string): HighlightLanguage;
export function tokenizeCode(
  source: string,
  language?: HighlightLanguage
): HighlightToken[];
export function highlightElement(
  codeEl: HighlightTargetElement | null,
  sourceText?: string | null,
  language?: HighlightLanguage
): void;
