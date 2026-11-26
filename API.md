# API de RVC WebUI

Referencia de los endpoints HTTP del webui de este fork (`webui.py`, **Gradio 3.14**), sacada de la
app corriendo (su `/config` + introspección de los eventos) y verificada contra ella en el contenedor
Docker del repo. Al final está el detalle de qué se probó por HTTP y qué no.

> **Antes de exponerlo**: no hay autenticación (`webui.py` no tiene opción para agregarla) y
> `GET /file=<ruta>` sirve **cualquier archivo dentro de `/app`**, modelos `.pth` incluidos. Dejá el
> puerto en `127.0.0.1`/LAN o detrás de un reverse proxy con auth que soporte websockets.

## Índice

- [Conceptos generales](#conceptos-generales)
- [Rutas fijas](#rutas-fijas)
- [Generadores: cómo llamarlos](#generadores-cómo-llamarlos)
- [Endpoints de inferencia](#endpoints-de-inferencia)
- [Separación de voz (pymss)](#separación-de-voz-pymss)
- [Entrenamiento](#entrenamiento)
- [Procesamiento de ckpt](#procesamiento-de-ckpt)
- [Errores comunes](#errores-comunes)
- [Qué está verificado](#qué-está-verificado)

---

## Conceptos generales

**Base URL**: `http://<host>:7865` (en los ejemplos, `$RVC`).

```bash
RVC=http://localhost:7865
```

### Request / response

Todos los endpoints de la app son `POST /run/<api_name>` (alias: `POST /api/<api_name>`) con un body
JSON cuyo `data` es la **lista posicional** de inputs, en el orden exacto de las tablas de abajo:

```json
{ "data": [ ...inputs... ], "session_hash": "opcional, ver generadores" }
```

Respuesta OK (HTTP 200):

```json
{ "data": [ ...outputs... ], "is_generating": false, "duration": 0.31, "average_duration": 0.31 }
```

### Estado global (importante)

El modelo de voz **no se pasa** a `infer_convert`: se carga antes con `infer_change_voice` y queda
cargado **para todo el servidor**. Consecuencias:

- Dos clientes usando voces distintas al mismo tiempo se pisan.
- Después de reiniciar el contenedor no hay modelo cargado: hay que volver a llamar a
  `infer_change_voice`.

### Tipos de datos

| Componente | Cómo se manda | Cómo vuelve |
|---|---|---|
| Número / slider | número JSON (`0.75`) | — |
| Texto / ruta | string. Las rutas son **del contenedor**; las relativas son relativas a `/app` (`opt` → `/app/opt`) | string |
| Radio / dropdown | string exacto de una de las opciones (ojo con los [valores traducidos](#valores-traducidos)) | — |
| Audio (entrada) | `{"name": "x.wav", "data": "data:audio/wav;base64,<...>"}` | — |
| Audio (salida) | — | `{"name": "/app/TEMP/tmpXXXX.wav", "data": null, "is_file": true}` → bajarlo con `GET /file=<name>` |
| Archivos múltiples | lista de objetos como el de audio, o `null` si no se usa | — |
| "Updates" de UI | — | `{"__type__": "update", "value": ..., "choices": [...], "visible": ...}` |

Los audios que subís y los que se generan se acumulan en `/app/TEMP`, que se vacía al reiniciar la app.

### Valores traducidos

Algunos radios comparan contra el **texto traducido al idioma del servidor**. Un valor que no coincide
**no da error**: se toma en silencio como la otra opción.

| Opción | Idioma por defecto (inglés) | Con `LC_ALL=es_ES.UTF-8` | Si mandás otra cosa |
|---|---|---|---|
| Sí / No | `"Yes"` / `"No"` | `"Sí"` / `"No"` | se toma como **No** |
| Tipo de dataset | `"Single speaker"` / `"Multiple speakers"` | igual que en inglés | se toma como **single** |

Para multi-hablante, `"多说话人"` funciona en cualquier idioma.

---

## Rutas fijas

| Método y ruta | Para qué |
|---|---|
| `GET /robots.txt` | **Healthcheck**: 24 bytes, ~1 ms, sin auth. La app recién responde cuando terminó de inicializarse. Usar con `curl -f`. |
| `GET /file=<ruta>` | Descarga un archivo de `/app` (audios generados, etc.). Fuera de `/app` devuelve 500. |
| `GET /config` | Definición completa de la UI y de todos los eventos (JSON grande). |
| `GET /queue/status` | Estado de la cola: `{"queue_size": 0, ...}`. |
| `POST /run/<api_name>` | Ejecuta un endpoint (ver abajo). |
| `WS /queue/join` | Protocolo de cola que usa la UI; el recomendado para [generadores](#generadores-cómo-llamarlos). |

Al pie de la UI está el link **"Use via API"** (`/?view=api`): la documentación automática de Gradio
con los 19 endpoints que tienen `api_name`. Sus ejemplos son REST simple, que para los
[generadores](#generadores-cómo-llamarlos) devuelve solo el primer paso.

### Eventos sin `api_name` (por `fn_index`)

Cualquier evento de la UI, tenga o no `api_name`, se puede ejecutar por `fn_index`:

- por REST: `POST /run/predict` con `{"fn_index": N, "data": [...]}`
- por [websocket](#b-websocket-queuejoin-lo-que-usa-la-ui), con ese mismo N

Así se llega a dos cosas que no tienen `api_name`: [construir el índice](#por-etapas) y
[cortar tareas](#cortar-una-tarea).

Los `fn_index` de este documento salen del `/config` de esta versión del fork. **Si la UI cambia al
actualizar el fork, los números cambian**: confirmalos en `GET /config` (es la posición dentro de
`dependencies`).

---

## Generadores: cómo llamarlos

Siete endpoints son **generadores**: van emitiendo progreso (`infer_convert_batch`, `pymss_separate`
y los cuatro `train_*`). Por REST simple **no se ejecutan completos**: una llamada a `/run/...`
devuelve solo el **primer** paso, con `"is_generating": true`, y el trabajo queda **congelado**
ahí (probado: un batch de 2 archivos procesó 1 y no siguió).

Dos formas correctas de llamarlos.

### A) REST repetido con el mismo `session_hash`

Se repite **la misma llamada, con los mismos datos y el mismo `session_hash`**, hasta que
`is_generating` sea `false`. Cada llamada bloquea hasta el paso siguiente. La última devuelve
`"data": [null]`, así que el estado final útil es el de la llamada anterior.

```python
import json, urllib.request

RVC = "http://localhost:7865"

def post(api_name, data, session_hash=None):
    body = {"data": data}
    if session_hash:
        body["session_hash"] = session_hash
    req = urllib.request.Request(f"{RVC}/run/{api_name}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

def run_generator(api_name, data, session_hash="mi-sesion-unica"):
    last = None
    while True:
        r = post(api_name, data, session_hash)
        if not r["is_generating"]:
            return last
        last = r["data"]
        print(last[0])  # texto de progreso
```

### B) Websocket `/queue/join` (lo que usa la UI)

Necesita el `fn_index` del endpoint (está en cada tabla). Secuencia de mensajes:

1. El servidor manda `send_hash` → el cliente responde `{"fn_index": N, "session_hash": "..."}`.
2. El servidor manda `estimation` y después `send_data` → el cliente responde
   `{"fn_index": N, "session_hash": "...", "data": [...]}`.
3. El servidor manda `process_starts`, luego varios `process_generating` (con `output.data`) y por
   último `process_completed` (con `success` y `output.data`).

```python
# pip install websockets
import asyncio, json, websockets

async def run_ws(fn_index, data, host="localhost:7865", session_hash="mi-sesion-unica"):
    async with websockets.connect(f"ws://{host}/queue/join", max_size=None) as ws:
        while True:
            m = json.loads(await ws.recv())
            if m["msg"] == "send_hash":
                await ws.send(json.dumps({"fn_index": fn_index, "session_hash": session_hash}))
            elif m["msg"] == "send_data":
                await ws.send(json.dumps({"fn_index": fn_index, "session_hash": session_hash, "data": data}))
            elif m["msg"] == "process_generating":
                print(m["output"]["data"][0])          # progreso
            elif m["msg"] == "process_completed":
                return m["success"], m["output"].get("data")
            elif m["msg"] == "queue_full":
                raise RuntimeError("cola llena")

# Ejemplo: batch (fn_index 5)
ok, out = asyncio.run(run_ws(5, [0, None, "/app/entrada", "/app/salida", None,
                                 0, "rmvpe", "", 0.75, 0, 0.25, 0.33, "wav"]))
```

**En las dos formas, no cortes la conexión hasta el final.** En el entrenamiento, el generador es el
que encadena las etapas (slicing → features → train → index): si dejás de consumirlo, el subproceso
que esté corriendo termina, pero la etapa siguiente no arranca. Lo mismo pasa si cerrás la pestaña
de la UI a mitad de un entrenamiento.

---

## Endpoints de inferencia

### `infer_refresh` — listar modelos de voz

Normal · `fn_index` 1 · sin inputs.

```bash
curl -s -X POST $RVC/run/infer_refresh -H 'Content-Type: application/json' -d '{"data":[]}'
```

```json
{"data":[{"choices":["Fp231rmvpe.pth","MiVoz.pth"],"__type__":"update"}], "is_generating":false, ...}
```

Lista los `.pth` que hay directamente en `/app/assets/weights/` (no busca en subcarpetas y la
extensión tiene que estar en minúscula).

### `infer_change_voice` — cargar (o descargar) un modelo

Normal · `fn_index` 6.

| # | Input | Tipo | Default |
|---|---|---|---|
| 0 | Nombre del modelo (`"MiVoz.pth"`), o `""` para descargarlo (⚠️ ver [errores comunes](#errores-comunes): después de descargar no se puede volver a cargar hasta reiniciar) | string | — |
| 1 | Protect (inferencia individual) | número 0–0.5 | 0.33 |
| 2 | Protect (batch) | número 0–0.5 | 0.33 |

```bash
curl -s -X POST $RVC/run/infer_change_voice -H 'Content-Type: application/json' -d '{"data":["MiVoz.pth",0.33,0.33]}'
```

Devuelve 6 updates. El que importa es **`data[4].value`: la ruta del `.index` detectado automáticamente**
(`""` si no encontró ninguno). Para que lo encuentre, el nombre del `.index` tiene que contener el del
modelo, y no puede contener "trained".

| # | Output |
|---|---|
| 0 | Slider de ID de hablante (`maximum` = cantidad de hablantes − 1) |
| 1 | Dropdown de hablantes (visible solo en modelos multi-hablante; trae `choices`) |
| 2, 3 | Protect de cada pestaña (se ocultan si el modelo no tiene pitch; en ese caso el #2 vuelve en 0.5 y el #3 en 0.33) |
| 4 | Índice para inferencia individual |
| 5 | Índice para batch |

### `infer_convert` — convertir un audio

Normal · `fn_index` 3 · **requiere un modelo cargado**.

| # | Input | Tipo | Default | Notas |
|---|---|---|---|---|
| 0 | ID de hablante | entero | 0 | `0` en modelos de un solo hablante |
| 1 | Hablante (dropdown multi-hablante) | string / `null` | `null` | si no es `null`, tiene prioridad sobre el #0 |
| 2 | Audio | [audio](#tipos-de-datos) | — | |
| 3 | Transposición | entero (semitonos) | 0 | +12 de hombre a mujer, −12 al revés |
| 4 | Algoritmo de pitch | `"pm"` / `"rmvpe"` / `"fcpe"` | `"rmvpe"` | |
| 5 | Ruta del índice | string | — | `""` para no usar índice; normalmente `data[4].value` de `infer_change_voice` |
| 6 | Peso del índice | 0–1 | 0.75 | más alto = más acento del modelo, y más artefactos |
| 7 | Resampleo de salida | 0–48000 | 0 | 0 = sin resampleo |
| 8 | Mezcla de envolvente de volumen | 0–1 | 0.25 | |
| 9 | Protect (consonantes sordas/respiración) | 0–0.5 | 0.33 | 0.5 = desactivado |

Outputs: `data[0]` texto de estado, `data[1]` audio (`name` → `GET /file=<name>`).

Flujo completo (probado):

```bash
curl -s -X POST $RVC/run/infer_change_voice -H 'Content-Type: application/json' -d '{"data":["MiVoz.pth",0.33,0.33]}'
```

```bash
printf '{"data":[0,null,{"name":"entrada.wav","data":"data:audio/wav;base64,%s"},0,"rmvpe","/app/assets/indices/added_IVF256_Flat_nprobe_1_MiVoz_v2.index",0.75,0,0.25,0.33]}' "$(base64 -w0 entrada.wav)" > req.json
```

```bash
curl -s -X POST $RVC/run/infer_convert -H 'Content-Type: application/json' --data-binary @req.json
```

```json
{"data":["【Single Inference】\nStatus：Success\n\nIndex：/app/assets/indices/...index\nElapsed time：...",
         {"name":"/app/TEMP/tmpkv45f_32.wav","data":null,"is_file":true}], "is_generating":false, ...}
```

```bash
curl -s -o salida.wav "$RVC/file=/app/TEMP/tmpkv45f_32.wav"
```

La salida es WAV PCM 16 bits, a la frecuencia del modelo (por ejemplo 40 kHz).

### `infer_convert_batch` — convertir una carpeta

**Generador** · `fn_index` 5 · requiere un modelo cargado.

| # | Input | Tipo | Default | Notas |
|---|---|---|---|---|
| 0 | ID de hablante | entero | 0 | |
| 1 | Hablante (multi-hablante) | string / `null` | `null` | |
| 2 | Carpeta de entrada (en el contenedor) | string | — | si existe, se ignora el #4 |
| 3 | Carpeta de salida | string | `"opt"` | relativa a `/app` |
| 4 | Archivos subidos | lista de audios / `null` | `null` | |
| 5 | Transposición | entero | 0 | |
| 6 | Algoritmo de pitch | `"pm"` / `"rmvpe"` / `"fcpe"` | `"rmvpe"` | |
| 7 | Ruta del índice | string | — | `data[5].value` de `infer_change_voice` |
| 8 | Peso del índice | 0–1 | 1 | |
| 9 | Resampleo de salida | 0–48000 | 0 | |
| 10 | Mezcla de envolvente | 0–1 | 1 | |
| 11 | Protect | 0–0.5 | 0.33 | |
| 12 | Formato | `"wav"` / `"flac"` / `"mp3"` / `"m4a"` | `"wav"` | |

Output: `data[0]` texto de progreso (`Progress：2/2 | Success：2 | Failed：0`). Los archivos quedan en
la carpeta de salida, con el mismo nombre que los de entrada.

### Endpoints auxiliares de la UI

| api_name | fn_index | Qué hace por API |
|---|---|---|
| `infer_clean` | 0 | Solo vacía el dropdown. **No descarga el modelo** (en la UI, la descarga la hace el evento encadenado: `infer_change_voice` con `""`). |
| `infer_check_index` / `infer_check_index_batch` | 2 / 4 | Input: ruta del índice. Si no existe, responde con error; si existe, no devuelve nada. Sirve para validar. |
| `infer_change_speaker_index_slider` | 7 | Inputs: `[modelo, id_hablante, dropdown]` → devuelve el índice del hablante (modelos multi-hablante). |
| `infer_change_speaker_index_dropdown` | 8 | Inputs: `[modelo, dropdown]` → igual que el anterior. |

---

## Separación de voz (pymss)

### `pymss_separate`

**Generador** · `fn_index` 10.

| # | Input | Tipo | Default |
|---|---|---|---|
| 0 | Modo (string exacto, en chino) | ver tabla | `"去混响"` |
| 1 | Carpeta de entrada | string | — |
| 2 | Carpeta de salida principal | string | `"opt"` |
| 3 | Archivos subidos (se ignoran si la carpeta existe) | lista / `null` | `null` |
| 4 | Carpeta de salida "residual" | string | `"opt"` |
| 5 | Formato | `"wav"` / `"flac"` / `"mp3"` / `"m4a"` | `"flac"` |

| Modo | Qué hace | Carpeta principal | Carpeta residual |
|---|---|---|---|
| `去混响` | quita reverb | `noreverb` | `reverb` |
| `去混响（激进）` | quita reverb (agresivo) | `noreverb` | `reverb` |
| `去伴奏` | separa la voz de la pista | `vocals` | `instrumental` |
| `去伴奏（激进）` | separa la voz (agresivo) | `vocals` | `other` |
| `提主旋律` | extrae la voz principal | `karaoke` | `other` |

Los archivos salen como `<nombre>_<stem>.<ext>` (por ejemplo `tema_vocals.wav`). Outputs:
`[texto de estado, html de progreso, botón, botón]`. En CPU es muy lento (~2 minutos para 6 segundos
de audio); con GPU es otra cosa.

---

## Entrenamiento

Los cuatro son **generadores** y orquestan subprocesos largos. Para entrenar conviene la UI. Si lo
automatizás, usá [websocket](#b-websocket-queuejoin-lo-que-usa-la-ui) y no cortes la conexión. Los
outputs son `[texto de estado, botón, botón, dropdown de modelos actualizado]` (los dos primeros
endpoints no traen el dropdown).

Para todos:

- **GPUs**: IDs separados por guión (`"0"`, `"0-1"`). `""` = CPU.
- **Dataset**: carpeta **dentro del contenedor** (montala como volumen) con los audios. El README
  recomienda 10 minutos o más de voz limpia.
- **Pretrained**: la regla es `assets/pretrained{"" si v1 | "_v2" si v2}/{"f0" si usa pitch}{G|D}{sr}.pth`.
  La UI lo ajusta sola cuando cambiás sr/versión/pitch; **por API tenés que mandar el par correcto**.
  Ejemplo: v2 + pitch + 48k → `assets/pretrained_v2/f0G48k.pth` y `assets/pretrained_v2/f0D48k.pth`.
- **Sample rate**: `"40k"` / `"48k"`, y `"32k"` solo con v2.
- **Resultado**: el modelo queda en `/app/assets/weights/<experimento>.pth` y el índice en
  `/app/logs/<experimento>/added_*.index`, enlazado en `/app/assets/indices/`.

### `train_start_all` — entrenamiento en un clic

**Generador** · `fn_index` 25. Hace todo: slicing → F0 + HuBERT → entrenamiento → índice.

| # | Input | Tipo | Default UI |
|---|---|---|---|
| 0 | Nombre del experimento | string | — |
| 1 | Sample rate | `"40k"` / `"48k"` / `"32k"` (v2) | `"40k"` |
| 2 | Usa pitch (necesario para canto) | `true` / `false` | `true` |
| 3 | Carpeta del dataset | string | — |
| 4 | ID de hablante | 0–109 | 0 |
| 5 | Procesos de CPU | entero | según CPU |
| 6 | Algoritmo de pitch | `"pm"` / `"rmvpe"` | `"rmvpe"` con GPU, `"pm"` sin GPU |
| 7 | Guardar cada N épocas | 1–50 | 5 |
| 8 | Épocas totales | 2–1200 | 20 |
| 9 | Batch size por GPU | 1–40 | según VRAM |
| 10 | Guardar solo el último ckpt | `"Yes"` / `"No"` [traducido](#valores-traducidos) | `"No"` |
| 11 | Pretrained G | ruta | `assets/pretrained_v2/f0G40k.pth` |
| 12 | Pretrained D | ruta | `assets/pretrained_v2/f0D40k.pth` |
| 13 | GPUs para entrenar | `"0"`, `"0-1"`, `""` | según GPUs |
| 14 | Cachear dataset en VRAM | `"Yes"` / `"No"` | `"No"` |
| 15 | Guardar modelo chico en cada guardado | `"Yes"` / `"No"` | `"No"` |
| 16 | Versión | `"v1"` / `"v2"` | `"v2"` |
| 17 | GPUs para RMVPE (`"0-0-1"` = 2 procesos en la GPU 0 y 1 en la GPU 1) | string | según GPUs |
| 18 | Tipo de dataset | `"Single speaker"` / `"Multiple speakers"` | `"Single speaker"` |

### Por etapas

| api_name | fn_index | Inputs (en orden) |
|---|---|---|
| `train_preprocess` | 12 | `[carpeta_dataset, experimento, sr, procesos_cpu, tipo_dataset]` |
| `train_extract_f0_feature` | 16 | `[gpus_hubert, procesos_cpu, algoritmo_pitch ("pm"/"rmvpe"), usa_pitch (bool), experimento, version, gpus_rmvpe]` |
| `train_start` | 21 | `[experimento, sr, usa_pitch, id_hablante, guardar_cada, epocas, batch, solo_ultimo, pretrained_G, pretrained_D, gpus, cache_vram, guardar_chico, version, tipo_dataset]` |
| *(sin api_name)* índice | 23 | `[experimento, version, tipo_dataset]`, por [`fn_index`](#eventos-sin-api_name-por-fn_index) y websocket |

Los valores y defaults son los mismos que en `train_start_all`. **`train_start` no construye el
índice**: hay que llamar al `fn_index` 23 después (`train_start_all` sí lo hace solo).

Con "Guardar modelo chico en cada guardado" en `"Yes"`, además del modelo final quedan modelos
intermedios `/app/assets/weights/<experimento>_e<época>_s<paso>.pth`, que también aparecen en la
lista de voces.

### Cortar una tarea

Los botones "Stop" no tienen `api_name`. Se llaman por REST con `fn_index` y sin datos, mientras
la tarea corre en otra conexión:

```bash
curl -s -X POST $RVC/run/predict -H 'Content-Type: application/json' -d '{"fn_index":26,"data":[]}'
```

| fn_index | Corta |
|---|---|
| 11 | separación pymss |
| 13 | `train_preprocess` |
| 17 | `train_extract_f0_feature` |
| 22 | `train_start` |
| 24 | construcción del índice |
| 26 | `train_start_all` |

El 26 está probado: cortó un entrenamiento de 500 épocas, respondió `Status：Stopped` y no dejó
procesos colgados. Los demás siguen el mismo mecanismo, pero no los probé uno por uno.

### `multispeaker_manifest_submit`

`fn_index` 31. Es el formulario del asistente de dataset multi-hablante (44 campos). Pensado para la
UI; no está documentado campo por campo.

---

## Procesamiento de ckpt

Todos son normales y devuelven un solo texto (`"Success"` o el traceback del error). Las rutas son del
contenedor. Guardan en `/app/assets/weights/`.

| api_name | fn_index | Inputs | Guarda en |
|---|---|---|---|
| `ckpt_show` | 36 | `[ruta_pth]` | — (devuelve `"Model information: ...\nSample rate: 40k\nPitch guidance: 1\nVersion: v2"`) |
| `ckpt_extract` | 38 | `[ruta_ckpt_G, nombre, sr ("32k"/"40k"/"48k"), pitch ("1"/"0"), info, version]` | `<nombre>.pth` |
| `ckpt_merge` | 34 | `[ruta_A, ruta_B, peso_A (0–1), sr, pitch ("Yes"/"No" traducido), info, nombre, version]` | `<nombre>.pth` |
| `ckpt_modify` | 35 | `[ruta_pth, info_nueva, nombre_salida]` | `<nombre_salida>` tal cual (**incluí `.pth`**); vacío = mismo nombre de archivo |

`ckpt_extract` convierte un checkpoint de entrenamiento (`logs/<exp>/G_*.pth`) en un modelo de
inferencia.

---

## Errores comunes

| Síntoma | Causa |
|---|---|
| HTTP 500 `{"error": null}` en `infer_convert` | No hay modelo cargado (por ejemplo, después de reiniciar). Llamá a `infer_change_voice`. El log del contenedor dice `'VC' object has no attribute 'net_g'`. |
| HTTP 500 `{"error": null}` en `infer_change_voice` | **Bug del fork**: después de descargar el modelo (`infer_change_voice` con `""`, o el botón de descargar voz de la UI), cargar otro falla con `'VC' object has no attribute 'net_g'`. Solución: reiniciar el contenedor. No uses la descarga. |
| HTTP 500 `{"error": "This app has no endpoint /api/x/."}` | `api_name` mal escrito. |
| Un generador devuelve `"is_generating": true` y no avanza | Lo llamaste por REST una sola vez. Ver [generadores](#generadores-cómo-llamarlos). |
| Una opción "Yes" no se aplica | Valor no traducido al idioma del servidor (ver [valores traducidos](#valores-traducidos)). |
| El modelo no aparece en `infer_refresh` | No está directamente en `/app/assets/weights/` o la extensión no es `.pth` en minúscula. |
| `infer_change_voice` devuelve índice `""` | El nombre del `.index` no contiene el del modelo, o contiene "trained". Pasá la ruta a mano. |
| `/file=...` devuelve 500 | La ruta está fuera de `/app` o no existe. |

---

## Qué está verificado

Todo lo siguiente se probó **por HTTP** contra la app corriendo en el contenedor, sin GPU. Se corrió
la misma batería completa con las variantes `cu128` y `cpu` del Dockerfile (18/18 en ambas); con
`cu118` se probó arranque e inferencia.

- Rutas fijas: `/robots.txt`, `/config`, `/queue/status`, `/file=` (incluido el acceso a `.pth`
  dentro de `/app` y el bloqueo fuera de `/app`) y la página "Use via API".
- Inferencia:
  - `infer_refresh`, `infer_clean`
  - `infer_change_voice`: carga, autodetección del índice, y descarga con `""` (y su bug)
  - `infer_convert` con entrada **WAV y MP3**, con y sin índice, y la descarga del resultado
  - `infer_check_index`: ruta válida e inexistente
  - `infer_change_speaker_index_slider`
  - `infer_convert_batch` de las tres formas: REST simple (se congela), REST repetido con
    `session_hash` y websocket
- `pymss_separate` (`去伴奏`) por websocket: `<nombre>_vocals` en la carpeta principal y
  `<nombre>_instrumental` en la residual.
- Entrenamiento por websocket:
  - por etapas: `train_preprocess` → `train_extract_f0_feature` → `train_start` → índice
    (`fn_index` 23)
  - `train_start_all` completo
  - stop por `fn_index` 26
- `"Yes"` aplicado y `"Sí"` (con el servidor en inglés) tomado en silencio como No, tanto en
  entrenamiento como en `ckpt_merge`.
- `ckpt_show`, `ckpt_extract`, `ckpt_merge`, `ckpt_modify`, y los errores de la tabla anterior.
- Los dos ejemplos de Python de este documento, ejecutados tal cual.

No probado: `multispeaker_manifest_submit`, los stops distintos del 26, y nada con GPU.
