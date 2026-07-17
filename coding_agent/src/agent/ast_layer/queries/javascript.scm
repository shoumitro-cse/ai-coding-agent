; queries/javascript.scm — captures for JS/JSX (plan §3.3.2).
(function_declaration
  name: (identifier) @function.name) @function.def

(method_definition
  name: (property_identifier) @function.name) @function.def

(class_declaration
  name: (identifier) @class.name) @class.def

(call_expression
  function: [
    (identifier)            @call.name
    (member_expression property: (property_identifier) @call.name)
  ]) @call.site

(import_statement source: (string) @import.from)
