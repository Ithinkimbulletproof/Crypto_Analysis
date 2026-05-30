---
description: 
alwaysApply: true
---

# Instructions for coding agents

Правила для агента: без вложенных импортов; комментарии — по минимуму (см. ниже).

## Imports

- Do **not** use nested imports (imports inside functions, methods, classes, or conditional blocks).
- Put all `import` and `from … import …` at the **top of the module** only, after the module docstring if any.
- If a circular import appears, fix it by restructuring (moving code, splitting modules, lazy hooks at call sites outside models, `apps.get_model` where appropriate), not by hiding imports inside functions.

## Comments

- Write **as few comments as possible**. Prefer clear names and small focused functions over comments.
- Do not add comments that merely restate the code. Reserve comments for non-obvious invariants, external contracts, or safety notes that cannot be expressed in code.
