; queries/rust.scm — captures for Rust (plan §3.3.2).
(function_item
  name: (identifier) @function.name) @function.def

(impl_item
  type: (type_identifier) @class.name) @class.def

(struct_item
  name: (type_identifier) @class.name) @class.def

(enum_item
  name: (type_identifier) @class.name) @class.def

(trait_item
  name: (type_identifier) @class.name) @class.def

(call_expression
  function: [
    (identifier)            @call.name
    (field_expression field: (field_identifier) @call.name)
    (scoped_identifier name: (identifier) @call.name)
  ]) @call.site

(use_declaration argument: (scoped_identifier) @import.from)
