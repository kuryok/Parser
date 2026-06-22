from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TABLE_LINE_RE = re.compile(r"^\s*\|.*\|.*\|?\s*$")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^\)]+\)")

# Linha de legenda típica de tabela/figura:
# "Tabela 3. Tratamento ...", "Table 3 - ...", "Tab. 3:", "Quadro 1.",
# "Figura 2.", "Figure 2 -", "Fig. 3:" etc.
TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:Tabela|Table|Tab\.|Quadro|Figura|Figure|Fig\.)\s+\d+[A-Za-z]?\s*[.\-–—:]",
    re.I,
)

CAPTION_ID_RE = re.compile(
    r"^\s*(?P<label>Tabela|Table|Tab\.|Quadro|Figura|Figure|Fig\.)\s+(?P<number>\d+[A-Za-z]?)",
    re.I,
)

# Linha de nota de rodapé de tabela: lista com marcador "-" ou "–".
FOOTNOTE_LINE_RE = re.compile(r"^\s*[-–—]\s+\S")


@dataclass
class Node:
    id: str
    type: str
    title: str | None = None
    text: str | None = None
    level: int | None = None
    parent_id: str | None = None
    children: list[Any] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _new_node(counter: dict[str, int], node_type: str, **kwargs: Any) -> Node:
    counter[node_type] = counter.get(node_type, 0) + 1
    return Node(id=f"{node_type}_{counter[node_type]:05d}", type=node_type, **kwargs)


def _flush_paragraph(buffer: list[str], parent: Node, counter: dict[str, int]) -> Node | None:
    if not buffer:
        return None
    text = "\n".join(buffer).strip()
    buffer.clear()
    if not text:
        return None
    node_type = "image" if IMAGE_RE.search(text) and len(text) < 500 else "paragraph"
    node = _new_node(counter, node_type, text=text, parent_id=parent.id)
    parent.children.append(node)
    return node


def _caption_key(caption: str | None) -> str | None:
    if not caption:
        return None
    first_line = caption.strip().splitlines()[0] if caption.strip() else ""
    match = CAPTION_ID_RE.match(first_line)
    if not match:
        return None
    label = match.group("label").lower().rstrip(".")
    number = match.group("number").lower()
    return f"{label}:{number}"


def _flush_table(
    buffer: list[str],
    parent: Node,
    counter: dict[str, int],
    *,
    caption: str | None = None,
    caption_inherited: bool = False,
    inherited_from_table_id: str | None = None,
) -> Node | None:
    if not buffer:
        return None
    text = "\n".join(buffer).strip()
    buffer.clear()
    if not text:
        return None

    meta: dict[str, Any] = {"format": "markdown"}
    if caption:
        meta["caption"] = caption
        meta["caption_key"] = _caption_key(caption)
        meta["caption_inherited"] = bool(caption_inherited)
        if caption_inherited:
            meta["continuation_table"] = True
            if inherited_from_table_id:
                meta["caption_inherited_from_table_id"] = inherited_from_table_id
    else:
        meta["caption_inherited"] = False

    node = _new_node(counter, "table", text=text, parent_id=parent.id, meta=meta)
    parent.children.append(node)
    return node


def _is_caption_paragraph(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    first_line = stripped.splitlines()[0]
    return bool(TABLE_CAPTION_RE.match(first_line)) and len(stripped.splitlines()) <= 3


def _is_footnote_paragraph(text: str) -> bool:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return False
    return all(FOOTNOTE_LINE_RE.match(ln) for ln in lines)


def _to_dict(node: Node) -> dict:
    data = asdict(node)
    data["children"] = [_to_dict(ch) if isinstance(ch, Node) else ch for ch in node.children]
    return data


def _normalize_heading(title: str) -> str:
    """Normaliza título de seção para detecção de duplicidade."""
    t = title.strip().lower()
    t = re.sub(r"\d+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _last_child(parent: Node) -> Node | None:
    if not parent.children:
        return None
    last = parent.children[-1]
    return last if isinstance(last, Node) else None


def _remove_last_child_if(parent: Node, node: Node) -> bool:
    if parent.children and parent.children[-1] is node:
        parent.children.pop()
        return True
    return False


def build_tree(
    markdown: str, 
    *, 
    source_file: str | None = None, 
    parser: str | None = None,
    recognized_tables_json: list[dict] | None = None,
) -> dict:
    counter: dict[str, int] = {}
    root = Node(
        id="document_00001",
        type="document",
        title=source_file,
        meta={"source_file": source_file, "parser": parser},
    )
    stack: list[Node] = [root]
    para_buffer: list[str] = []
    table_buffer: list[str] = []
    orphan_lines_before_first_heading = 0
    seen_heading = False

    last_table_node: Node | None = None
    last_table_caption: str | None = None
    can_inherit_caption = False

    # Caption direta pendente: vem de parágrafo "Tabela N. ..." antes da próxima tabela.
    pending_caption: str | None = None

    # title normalizado -> lista de nodes `section`, para detecção de headings repetidos.
    heading_nodes_by_norm: dict[str, list[Node]] = {}

    table_meta_queue = recognized_tables_json or []
    table_index = 0

    def reset_table_context(*, keep_for_continuation: bool = False) -> None:
        nonlocal last_table_node, last_table_caption, can_inherit_caption
        if keep_for_continuation:
            return
        last_table_node = None
        last_table_caption = None
        can_inherit_caption = False

    def flush_table_with_caption() -> None:
        nonlocal last_table_node, last_table_caption, pending_caption, can_inherit_caption, table_index
        if not table_buffer:
            return

        caption = pending_caption
        inherited = False
        inherited_from_id: str | None = None

        if caption is None and can_inherit_caption and last_table_caption:
            caption = last_table_caption
            inherited = True
            inherited_from_id = last_table_node.id if last_table_node is not None else None

        tbl_node = _flush_table(
            table_buffer,
            stack[-1],
            counter,
            caption=caption,
            caption_inherited=inherited,
            inherited_from_table_id=inherited_from_id,
        )

        if tbl_node is not None:
            if table_index < len(table_meta_queue):
                tmeta = table_meta_queue[table_index]
                tbl_node.meta["confidence"] = tmeta.get("confidence", 0.0)
                tbl_node.meta["table_warnings"] = tmeta.get("warnings", [])
                if "prose_rendering" in tmeta:
                    tbl_node.meta["prose_rendering"] = tmeta["prose_rendering"]
                table_index += 1

            last_table_node = tbl_node
            if caption:
                last_table_caption = caption
                can_inherit_caption = True
            else:
                can_inherit_caption = False
        pending_caption = None

    def handle_possible_footnote(para_node: Node | None) -> bool:
        """Anexa nota ao último node de tabela. Retorna True se consumiu o parágrafo."""
        nonlocal can_inherit_caption
        if (
            para_node is not None
            and last_table_node is not None
            and _is_footnote_paragraph(para_node.text or "")
        ):
            if _remove_last_child_if(stack[-1], para_node):
                existing = last_table_node.meta.get("footnotes", "")
                text = para_node.text or ""
                combined = (existing + "\n" + text).strip("\n") if existing else text
                last_table_node.meta["footnotes"] = combined
                # Depois de footnote, encerramos o grupo de continuação:
                # a próxima tabela sem legenda não deve herdar a legenda anterior.
                can_inherit_caption = False
                return True
        return False

    for raw in markdown.splitlines():
        line = raw.rstrip()
        heading = HEADING_RE.match(line)
        is_table = bool(TABLE_LINE_RE.match(line))

        if heading:
            flush_table_with_caption()
            para_node = _flush_paragraph(para_buffer, stack[-1], counter)
            handle_possible_footnote(para_node)

            level = len(heading.group(1))
            title = heading.group(2).strip()
            while len(stack) > 1 and (stack[-1].level or 0) >= level:
                stack.pop()
            parent = stack[-1]
            node = _new_node(counter, "section", title=title, level=level, parent_id=parent.id)
            parent.children.append(node)
            stack.append(node)
            seen_heading = True
            pending_caption = None
            reset_table_context()

            norm = _normalize_heading(title)
            heading_nodes_by_norm.setdefault(norm, []).append(node)
            continue

        if is_table:
            para_node = _flush_paragraph(para_buffer, stack[-1], counter)

            if para_node is None:
                # A legenda pode já estar como último parágrafo da seção atual
                # por haver linha em branco entre legenda e tabela.
                last = _last_child(stack[-1])
                if last is not None and last.type == "paragraph" and _is_caption_paragraph(last.text or ""):
                    para_node = last

            if para_node is not None and _is_caption_paragraph(para_node.text or ""):
                if _remove_last_child_if(stack[-1], para_node):
                    pending_caption = para_node.text
                    # Nova legenda inicia novo grupo de tabela/continuação.
                    can_inherit_caption = False
            elif para_node is not None:
                # Texto real imediatamente antes da tabela: não herdar legenda velha.
                reset_table_context()

            table_buffer.append(line)
            continue

        # Saindo de bloco de tabela.
        flush_table_with_caption()

        if not line.strip():
            para_node = _flush_paragraph(para_buffer, stack[-1], counter)
            if not handle_possible_footnote(para_node) and para_node is not None:
                reset_table_context()
            # Linha em branco sozinha entre duas tabelas não quebra herança.
            continue

        if not seen_heading:
            orphan_lines_before_first_heading += 1
        para_buffer.append(line)

    # Flush final.
    flush_table_with_caption()
    final_para = _flush_paragraph(para_buffer, stack[-1], counter)
    if not handle_possible_footnote(final_para) and final_para is not None:
        reset_table_context()

    # Detecção de headings duplicados/repetidos.
    duplicate_heading_groups = 0
    duplicate_heading_nodes = 0
    for norm, nodes in heading_nodes_by_norm.items():
        if len(nodes) > 1 and norm:
            duplicate_heading_groups += 1
            duplicate_heading_nodes += len(nodes)
            for n in nodes:
                n.meta["duplicate_heading"] = True
                n.meta["duplicate_heading_count"] = len(nodes)
                n.meta["duplicate_heading_norm"] = norm

    tree = _to_dict(root)
    tree["meta"]["node_counts"] = counter
    tree["meta"]["orphan_lines_before_first_heading"] = orphan_lines_before_first_heading
    tree["meta"]["duplicate_heading_groups"] = duplicate_heading_groups
    tree["meta"]["duplicate_heading_nodes"] = duplicate_heading_nodes

    # Sinais de qualidade tabela <-> caption/footnotes.
    table_count = counter.get("table", 0)
    tables_with_caption = 0
    tables_with_caption_direct = 0
    tables_with_caption_inherited = 0
    tables_with_footnotes = 0
    continuation_tables = 0

    def _count_table_meta(node: dict) -> None:
        nonlocal tables_with_caption, tables_with_caption_direct
        nonlocal tables_with_caption_inherited, tables_with_footnotes, continuation_tables
        if node.get("type") == "table":
            meta = node.get("meta") or {}
            if meta.get("caption"):
                tables_with_caption += 1
                if meta.get("caption_inherited"):
                    tables_with_caption_inherited += 1
                else:
                    tables_with_caption_direct += 1
            if meta.get("continuation_table"):
                continuation_tables += 1
            if meta.get("footnotes"):
                tables_with_footnotes += 1
        for ch in node.get("children", []):
            _count_table_meta(ch)

    _count_table_meta(tree)
    tree["meta"]["table_count"] = table_count
    tree["meta"]["tables_with_caption"] = tables_with_caption
    tree["meta"]["tables_with_caption_direct"] = tables_with_caption_direct
    tree["meta"]["tables_with_caption_inherited"] = tables_with_caption_inherited
    tree["meta"]["continuation_tables"] = continuation_tables
    tree["meta"]["tables_with_footnotes"] = tables_with_footnotes
    tree["meta"]["tables_without_caption"] = table_count - tables_with_caption
    tree["meta"]["tables_without_footnotes"] = table_count - tables_with_footnotes

    return tree


def flatten_nodes(tree: dict) -> list[dict]:
    nodes: list[dict] = []

    def walk(node: dict, path: list[str]) -> None:
        title = node.get("title")
        new_path = path + ([title] if title else [])
        item = dict(node)
        item.pop("children", None)
        item["path"] = new_path
        nodes.append(item)
        for ch in node.get("children", []):
            walk(ch, new_path)

    walk(tree, [])
    return nodes
