# FIX A (FE) — H1, M6 parcial, M7, M13, M15, M16
Base: `EduApp_Frontend/src/views/teacherAgent` (rama pablo, sin commit). ESLint react-app: 0 errores.

- H1: `Poa/index.js`, `Agenda/index.js`, `Agenda/AgendaDialogs.js`: cada Dialog con request recibe `busy`
  (deshabilita X/Escape/backdrop) y su boton Cancelar/Cerrar se deshabilita; todos los updaters
  async usan `prev => prev ? {...prev,...} : prev`; los submit/confirm salen si el estado ya es null.
  `MiDia/TaskDialog.js`: `busy` al Dialog y Cancelar deshabilitado.
- M6: `layout/Dialog.js`: pila de dialogos (solo el superior atiende Escape/Tab) y foco devuelto al
  disparador original (raiz de la pila) si el elemento previo ya no existe.
- M7: `Seguimiento/StudentTable.js`: acciones de fila siempre `outline`.
- M13: `MiDia/index.js` `goPrepare`: si hay flujo/borrador sin guardar y llega una tarea, pide
  confirmar (Aceptar = nueva preparacion; Cancelar = continuar la actual). Se agrego `confirm` del contexto.
- M15: `state/TeacherAgentContext.js` CHAT_VIEW: agenda y poa -> "dia" (backend `assistant.VIEWS` solo
  conoce dia/preparar/seguimiento/evidencias; texto degradado honesto se conserva).
- M16: `providers/teacherAgent/index.js`: `preparePlan` y `createEvidence` envian `idempotency_key`
  estable (respeta uno explicito; si no, uuid por carga util reutilizado en reintentos y renovado tras exito).
No se tocaron Evidencias/* ni AI/backend. M13 parcial: no se arreglaron closures de `useAssistantConfig`.
