# 模型文件放这里

本目录应有两个文件（仓库里没有，需自己下）：

| 文件名 | 大小 | 用途 |
|---|---|---|
| `rmbg14_quant.onnx` | 约 42 MB | 抠图（RMBG-1.4 量化版） |
| `siggraph17.pth` | 约 130 MB | 黑白上色（siggraph17） |

程序启动时会按这个顺序找抠图模型：`rmbg14` → `rmbg14_quant` → `rmbg14_fp16` → `isnet-general-use` → `u2net` → `u2netp`，命中哪个用哪个；一个都没有时，抠图模式会提示找不到模型。

## 抠图模型

任选其一放进本目录：

- BRIA RMBG-1.4（推荐，onnx 量化版，42MB）
  - HuggingFace：`https://huggingface.co/briaai/RMBG-1.4`
  - 国内镜像：把域名换成 `https://hf-mirror.com/` 同一个路径即可
- 或者用 rembg 自带的 u2net / isnet-general-use 的 onnx 版本，改名为 `u2net.onnx` / `isnet-general-use.onnx` 也能认

> 注意：`u2net` 下到一半的文件（几 MB）别留在目录里，会被误认。

## 上色模型

- 结构代码在本仓库 `colorizers/`（已去掉 `IPython` 依赖，可直接 `import`）
- 权重 `siggraph17-df00044c.pth` 约 130.5MB（136,787,426 字节），下完改名为 `siggraph17.pth`

下载源（实测可用，需带 `?download=true` 才快）：

```
https://hf-mirror.com/<仓库路径>/ckpt/colorization/siggraph17-df00044c.pth?download=true
```

官方地址虽然存在但极慢（`colorizers.s3.us-east-2.amazonaws.com` 实测 2KB/s），建议用上面的镜像，并且**分块续传**下载——单条 curl 中途断了会从头再来。

## 校验

文件下完对一下大小：

```
42,300,000 字节左右   rmbg14_quant.onnx
136,787,426 字节      siggraph17.pth
```

大小不对就是没下完，删掉重下。