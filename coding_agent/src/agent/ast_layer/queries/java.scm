; queries/java.scm — captures for Java (plan §3.3.2).
(method_declaration
  name: (identifier) @function.name) @function.def

(constructor_declaration
  name: (identifier) @function.name) @function.def

(class_declaration
  name: (identifier) @class.name) @class.def

(interface_declaration
  name: (identifier) @class.name) @class.def

(enum_declaration
  name: (identifier) @class.name) @class.def

(method_invocation
  name: (identifier) @call.name) @call.site

(import_declaration (scoped_identifier) @import.from)
