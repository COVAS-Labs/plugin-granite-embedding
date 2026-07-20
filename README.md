# COVAS:NEXT Plugin Granite Embedding

Run embeddings locally using IBM Granite Embedding 97M multilingual r2 via q8 ONNX Runtime.

The plugin packages `onnx/model_quint8_avx2.onnx` from `ibm-granite/granite-embedding-97m-multilingual-r2`.

## Model Formats

The plugin detects ONNX files in `model/onnx/` and exposes a **Model format** selector when more than one is present. The packaged AVX2 Q8 model remains the default.

To add another compatible format, download its ONNX file into `model/onnx/`. It shares the tokenizer and configuration already stored in `model/`; restart COVAS:NEXT after adding the file, then select it from the provider settings.

## Provider

- `granite-embedding`

## Packaging

Use `./pack.sh` or `./pack.ps1` to package the plugin.
