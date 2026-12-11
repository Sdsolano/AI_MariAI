# Sembrar sesión para ver `#/agente-docente` en el navegador

1. Con el dev server en http://localhost:3001 (proxy :5099 y AI :8000 arriba), abre http://localhost:3001/ y en consola:
```js
localStorage.setItem("persist:root", JSON.stringify({
  authUser: "true",
  dataUser: JSON.stringify({ iddocente: 27, nombres: "Docente", apellidos: "Prueba",
    perfil: "Docente",            // IMPRESCINDIBLE
    session: "dev", uuid_institucion: "default", rol: "Docente" }),
  sidebarShow: "true", correosPendientes: "0", countPQRS: "0", tokenExpiresIn: "\"\"",
  _persist: JSON.stringify({ version: -1, rehydrated: true })
}));
location.reload();
```
2. Ve a http://localhost:3001/#/agente-docente.

Diferencia con el procedimiento del encargo: sin `perfil: "Docente"` el `AppHeader` (src/components/appHeaderAcces/AppHeader/AppHeader.js) muestra "Acceso restringido / No tiene permiso para acceder a este módulo". Con `perfil` el chrome (rail, cabecera, "Expira") carga y el módulo funciona.
Para ver 3 columnas hace falta un viewport >= 900 px (en el panel integrado usar resize_window 1440x900 y volver a `desktop` al terminar).
Nota: tras iniciar una guía queda `ta_session_id` en localStorage y al recargar se restaura la pantalla "Preparar clase".

## Verificación de "sin cambio visual" usada en P0
Antes y después del refactor se recorrió Mi día, Preparar clase, Evidencias, Agenda, POA y Planes (clic en la columna izquierda, espera 2,5 s) guardando `document.querySelector('.tp-shell').outerHTML` (horas normalizadas) y se comparó: las 6 vistas quedaron IDÉNTICAS.
