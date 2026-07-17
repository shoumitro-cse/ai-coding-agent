; queries/go.scm — captures for Go (plan §3.3.2).
(function_declaration
  name: (identifier) @function.name) @function.def

(method_declaration
  name: (field_identifier) @function.name) @function.def

(type_declaration
  (type_spec
    name: (type_identifier) @class.name)) @class.def

(call_expression
  function: [
    (identifier)            @call.name
    (selector_expression field: (field_identifier) @call.name)
  ]) @call.site

(import_spec path: (interpreted_string_literal) @import.from)
