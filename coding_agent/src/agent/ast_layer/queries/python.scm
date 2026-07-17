; queries/python.scm — captures for Python (kept for tree-sitter parity, §3.3.2).
; The Python adapter still owns the canonical AST extraction; this file
; exists so :mod:`treesitter` can answer error / docstring queries on
; Python files from the same code path as other languages.
(function_definition
  name: (identifier) @function.name) @function.def

(class_definition
  name: (identifier) @class.name) @class.def

(call
  function: [
    (identifier)               @call.name
    (attribute attribute: (identifier) @call.name)
  ]) @call.site

(import_statement (dotted_name) @import.from)
(import_from_statement module_name: (dotted_name) @import.from)
