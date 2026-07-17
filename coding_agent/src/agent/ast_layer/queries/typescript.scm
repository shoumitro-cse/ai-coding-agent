; queries/typescript.scm — captures for TypeScript (plan §3.3.2).
(function_declaration
  name: (identifier) @function.name) @function.def

(method_definition
  name: (property_identifier) @function.name) @function.def

(method_signature
  name: (property_identifier) @function.name) @function.def

(class_declaration
  name: (type_identifier) @class.name) @class.def

(interface_declaration
  name: (type_identifier) @class.name) @class.def

(type_alias_declaration
  name: (type_identifier) @class.name) @class.def

(call_expression
  function: [
    (identifier)            @call.name
    (member_expression property: (property_identifier) @call.name)
  ]) @call.site

(import_statement source: (string) @import.from)
