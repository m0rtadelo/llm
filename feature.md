# Objective

Add option to set the interference engine (llama.cpp, strata, etc.)

## Context

Actualmente la aplicación tiene definida en el archivo config.json el motor que ejecutará el modelo y en el archivo models.json tiene un listado de definición de modelos y parámetros.

Al recibir una petición para usar un modelo, llm carga dicho modelo con los parámetros indicados en models.json usando el motor de config.json.

## Cambio

config.json será el motor por defecto (esto no cambia) pero quiero poder definir otro motor (versión de llama u otro motor no llama) a modelos específicos en models.json.
Para ello, hay que realizar los siguiengtes cambios:

## archivo config.json

Agregar un objeto que permita definir nuevos modelos, ejemplo:

```
{
  "llama-server": "llama-server",
  "llama-params": [],
  "port": 11434,
  "host": "0.0.0.0",
  "idle_timeout": 300,
  "load_timeout": 600,
  "llama_log_level": "info",
  "engines": {
    "llama.cpp-1": {
        "server": "c:\\path\\llama-server",
        "params": [],
    }
  }
}
```

en el ejemplo anterior habremos definido un nuevo motor (llama.cpp-1), que ejecutará el binario y parámetros definidos. Es decir, reemplaza llama-server y llama-params.

En el archivo models.json podremos definir el nuevo motor para un modelo específico, ejemplo:

```
  {
    "name": "deepseek-coder",
    "path": "D:\\models\\deepseek-coder.gguf",
    "engine": "llama.cpp-1",
    "params": {
      "ctx-size": 8192,
      "n-gpu-layers": 50,
      "threads": 8,
      "temp": 0.1
    }
  }
```
en el ejemplo anterior definimos el nuevo valor "engine" indicando el nombre del engine definido en config.json. Para este caso, llm deberá usar el binario indicado en engines>llama.cpp-1 del archivo config.json.

el binario indicado en llama-server y llama-params será el por defecto y deberá usarse siempre que no haya una definición de engine específica en la defininición del modelo del archivo models.json