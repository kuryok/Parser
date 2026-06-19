"""Teste rapido dos perfis de scoring dinamico."""
from postprocess.scoring import compute_aggregate_score, _infer_doc_profile

# --- Documento puramente textual (ex: Constituicao Federal) ---
quality_text = {
    'table_stats': {'html_tables_found': 0, 'html_tables_converted': 0, 'html_tables_failed': 0},
    'table_health': {
        'is_table_heavy': False, 'html_tables_found': 0,
        'table_volume_compression_expected': False, 'healthy_table_conversion': True,
        'clean_removed_lines': 0, 'residual_html_table_tags': 0,
        'markdown_tables_irregular_columns': 0, 'markdown_tables_empty_header_cells': 0,
        'markdown_tables_found': 0,
    },
    'cleaned': {'markdown_tables_found': 0, 'lines': 7000, 'html_table_tags': 0, 'markdown_table_lines': 0},
    'content_retention': {'chars_no_space': 0.97, 'words': 0.96},
    'content_fidelity': {'sentence_preservation': 0.92, 'raw_sentences': 3000},
    'noise_score': {'raw': 0.10, 'cleaned': 0.02},
    'structure_meta': {'table_count': 0, 'tables_with_caption': 0, 'duplicate_heading_groups': 0, 'orphan_lines_before_first_heading': 0},
    'clean_stats': {'removed_lines': []},
    'retention': {'chars_no_space': 0.97, 'words': 0.96},
}
profile, signals = _infer_doc_profile(quality_text)
result = compute_aggregate_score(quality_text)
print("[TEXT_HEAVY]")
print(f"  profile={profile} | score={result['total']} grade={result['grade']}")
print(f"  weights={result['weights']}")
print(f"  reasons={signals['profile_reasons']}")
print()

# --- Documento com muitas tabelas HTML (ex: bula farmaceutica) ---
quality_tables = {
    'table_stats': {'html_tables_found': 12, 'html_tables_converted': 12, 'html_tables_failed': 0},
    'table_health': {
        'is_table_heavy': True, 'html_tables_found': 12,
        'table_volume_compression_expected': True, 'healthy_table_conversion': True,
        'clean_removed_lines': 0, 'residual_html_table_tags': 0,
        'markdown_tables_irregular_columns': 0, 'markdown_tables_empty_header_cells': 0,
        'markdown_tables_found': 12,
    },
    'cleaned': {'markdown_tables_found': 12, 'lines': 500, 'html_table_tags': 0, 'markdown_table_lines': 100},
    'content_retention': {'chars_no_space': 0.72, 'words': 0.75},
    'content_fidelity': {'sentence_preservation': 0.88, 'raw_sentences': 200},
    'noise_score': {'raw': 0.05, 'cleaned': 0.01},
    'structure_meta': {'table_count': 12, 'tables_with_caption': 10, 'duplicate_heading_groups': 0, 'orphan_lines_before_first_heading': 0},
    'clean_stats': {'removed_lines': []},
    'retention': {'chars_no_space': 0.72, 'words': 0.75},
}
profile, signals = _infer_doc_profile(quality_tables)
result = compute_aggregate_score(quality_tables)
print("[TABLE_HEAVY]")
print(f"  profile={profile} | score={result['total']} grade={result['grade']}")
print(f"  weights={result['weights']}")
print(f"  reasons={signals['profile_reasons']}")
print()

# --- Documento misto ---
quality_mixed = {
    'table_stats': {'html_tables_found': 3, 'html_tables_converted': 3, 'html_tables_failed': 0},
    'table_health': {
        'is_table_heavy': True, 'html_tables_found': 3,
        'table_volume_compression_expected': False, 'healthy_table_conversion': True,
        'clean_removed_lines': 0, 'residual_html_table_tags': 0,
        'markdown_tables_irregular_columns': 0, 'markdown_tables_empty_header_cells': 0,
        'markdown_tables_found': 3,
    },
    'cleaned': {'markdown_tables_found': 3, 'lines': 800, 'html_table_tags': 0, 'markdown_table_lines': 20},
    'content_retention': {'chars_no_space': 0.94, 'words': 0.93},
    'content_fidelity': {'sentence_preservation': 0.90, 'raw_sentences': 500},
    'noise_score': {'raw': 0.08, 'cleaned': 0.02},
    'structure_meta': {'table_count': 3, 'tables_with_caption': 2, 'duplicate_heading_groups': 1, 'orphan_lines_before_first_heading': 2},
    'clean_stats': {'removed_lines': []},
    'retention': {'chars_no_space': 0.94, 'words': 0.93},
}
profile, signals = _infer_doc_profile(quality_mixed)
result = compute_aggregate_score(quality_mixed)
print("[BALANCED]")
print(f"  profile={profile} | score={result['total']} grade={result['grade']}")
print(f"  weights={result['weights']}")
print(f"  reasons={signals['profile_reasons']}")
print()

# --- Verifica compatibilidade com schema antigo ---
assert 'total' in result
assert 'grade' in result
assert 'components' in result
assert 'weights' in result
assert 'breakdown' in result
assert 'diagnostics' in result
assert 'doc_profile' in result['diagnostics']
assert 'profile_signals' in result['diagnostics']
print("Schema compatibilidade: OK")
