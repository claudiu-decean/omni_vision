# Changelog

## [0.5.0](https://github.com/claudiu-decean/omni_vision/compare/omni-vision-v0.4.0...omni-vision-v0.5.0) (2027-01-02)


### Features

* **export:** export detectors to CoreML ([#93](https://github.com/claudiu-decean/omni_vision/issues/93)) ([363e868](https://github.com/claudiu-decean/omni_vision/commit/363e8688d6f2504eaa37f0bd0c1b0cf8037ebb56))
* **export:** export detectors to ONNX ([#92](https://github.com/claudiu-decean/omni_vision/issues/92)) ([013687b](https://github.com/claudiu-decean/omni_vision/commit/013687bb931d0592bdf6c3aa0d518c22209ef713))
* **model:** make every detector part exportable to ONNX ([#87](https://github.com/claudiu-decean/omni_vision/issues/87)) ([ff31783](https://github.com/claudiu-decean/omni_vision/commit/ff31783dc623fd2f11126f514b81f3477bcd1d1b))


### Performance Improvements

* optimize frozen-encoder MPS training and set default batch sizes ([#97](https://github.com/claudiu-decean/omni_vision/issues/97)) ([1047f73](https://github.com/claudiu-decean/omni_vision/commit/1047f7303511233ad65ca0af13096be9e96880a7))

## [0.4.0](https://github.com/claudiu-decean/omni_vision/compare/omni-vision-v0.3.0...omni-vision-v0.4.0) (2027-01-01)


### Features

* **configs:** train the first BEVFormer v2 detector ([#68](https://github.com/claudiu-decean/omni_vision/issues/68)) ([20c8227](https://github.com/claudiu-decean/omni_vision/commit/20c82273648d682ebe7d062ba2d36b26503abbd3))
* **eval:** evaluate detectors and write nuScenes results ([#75](https://github.com/claudiu-decean/omni_vision/issues/75)) ([dba6755](https://github.com/claudiu-decean/omni_vision/commit/dba6755b113635117a7353a89ffae1b82db54d51))
* **metrics:** add the nuScenes detection metrics ([#70](https://github.com/claudiu-decean/omni_vision/issues/70)) ([0fbab4d](https://github.com/claudiu-decean/omni_vision/commit/0fbab4d88bcecaeddf98e410121a5c130807f13f))
* **model:** add a detection head and Hungarian matcher ([#66](https://github.com/claudiu-decean/omni_vision/issues/66)) ([67192ee](https://github.com/claudiu-decean/omni_vision/commit/67192ee34e75d57134c5c4d648045ede5ca33348))
* **model:** add deformable attention ([#64](https://github.com/claudiu-decean/omni_vision/issues/64)) ([c76135c](https://github.com/claudiu-decean/omni_vision/commit/c76135c54b037cc7719a92ce46582c0735ec3101))
* **model:** add the bevformer_v2 encoder ([#65](https://github.com/claudiu-decean/omni_vision/issues/65)) ([89095e6](https://github.com/claudiu-decean/omni_vision/commit/89095e6702cecbdd4a765cdb4aea4231c2a0693c))
* **model:** add the ipm BEV encoder and contract tests for components ([#63](https://github.com/claudiu-decean/omni_vision/issues/63)) ([219fceb](https://github.com/claudiu-decean/omni_vision/commit/219fceb61fd1d1ef1f436891909f184c6986d340))
* **models:** fuse the BEV maps of earlier frames ([#74](https://github.com/claudiu-decean/omni_vision/issues/74)) ([d1bd97a](https://github.com/claudiu-decean/omni_vision/commit/d1bd97a951c06923bb8c7a424ccb37a27f0d817a))
* **model:** take several cameras and add a multi-level neck ([#62](https://github.com/claudiu-decean/omni_vision/issues/62)) ([7fd2606](https://github.com/claudiu-decean/omni_vision/commit/7fd26065d1e87c60b894656c0439f2910013ad9d))
* **pipeline:** add the BEVFormer v2 pipeline and the large model ([#76](https://github.com/claudiu-decean/omni_vision/issues/76)) ([f6a760a](https://github.com/claudiu-decean/omni_vision/commit/f6a760a6f8db066886e8842b30add6514f9d71cf))
* **pipeline:** resume a pipeline that was stopped or failed ([#60](https://github.com/claudiu-decean/omni_vision/issues/60)) ([5a33e64](https://github.com/claudiu-decean/omni_vision/commit/5a33e6477998acd7a9b23b20816e571bffc6ead6))
* **pipeline:** try detector stages on one sample before training ([#69](https://github.com/claudiu-decean/omni_vision/issues/69)) ([b434bf5](https://github.com/claudiu-decean/omni_vision/commit/b434bf59c2137acf10ec580b425033c6b55bec2b))
* **tasks:** add the detect_3d task and its losses ([#67](https://github.com/claudiu-decean/omni_vision/issues/67)) ([61add0c](https://github.com/claudiu-decean/omni_vision/commit/61add0cdf430581ed89690f5e4efeeab47418f86))
* **tasks:** add the targets for perspective supervision ([#72](https://github.com/claudiu-decean/omni_vision/issues/72)) ([29b77a3](https://github.com/claudiu-decean/omni_vision/commit/29b77a3d7b259c694d78e82be131c0da02166214))
* **tasks:** train the backbone with perspective supervision ([#73](https://github.com/claudiu-decean/omni_vision/issues/73)) ([9749f7f](https://github.com/claudiu-decean/omni_vision/commit/9749f7f84c287cb4c8e0b612a288fcec40504676))
* **train:** log the nuScenes scores and keep the best NDS ([#71](https://github.com/claudiu-decean/omni_vision/issues/71)) ([2a85018](https://github.com/claudiu-decean/omni_vision/commit/2a850185874052a04e46ef385293221c61ee72c9))


### Bug Fixes

* **eval:** complete all files before replacing the earlier ones ([#79](https://github.com/claudiu-decean/omni_vision/issues/79)) ([c81aef5](https://github.com/claudiu-decean/omni_vision/commit/c81aef5728d4902d3745968a65d853d8449ebcf9))
* **eval:** remove only the files of the earlier evaluation ([#77](https://github.com/claudiu-decean/omni_vision/issues/77)) ([f8c4edf](https://github.com/claudiu-decean/omni_vision/commit/f8c4edfb99d961b30e28457ead59467a53803eb3))


### Documentation

* **spec:** record the last checks of both epics ([#80](https://github.com/claudiu-decean/omni_vision/issues/80)) ([a4404b6](https://github.com/claudiu-decean/omni_vision/commit/a4404b64e27b310828df3eeeb4b97444d52d2301))

## [0.3.0](https://github.com/claudiu-decean/omni_vision/compare/omni-vision-v0.2.0...omni-vision-v0.3.0) (2026-12-31)


### Features

* **pipeline:** run the stages with one command ([#58](https://github.com/claudiu-decean/omni_vision/issues/58)) ([47f9350](https://github.com/claudiu-decean/omni_vision/commit/47f935039c4f0673f20d4786bf41db5632e11b0a))

## [0.2.0](https://github.com/claudiu-decean/omni_vision/compare/omni-vision-v0.1.0...omni-vision-v0.2.0) (2026-12-31)


### Features

* **cache:** offline teacher-feature cache ([#32](https://github.com/claudiu-decean/omni_vision/issues/32)) ([1e1a290](https://github.com/claudiu-decean/omni_vision/commit/1e1a290e84efe2fa4ccd2a5c41e7a4359d4b9b10))
* **core:** component registry, shared types and Hydra config tree ([#14](https://github.com/claudiu-decean/omni_vision/issues/14)) ([2a81cbb](https://github.com/claudiu-decean/omni_vision/commit/2a81cbb08fe0e28788022cdcc4b84db08032db4d))
* **data:** add 3D geometry, boxes and the official nuScenes split ([#52](https://github.com/claudiu-decean/omni_vision/issues/52)) ([a595b5b](https://github.com/claudiu-decean/omni_vision/commit/a595b5be56219aaacf501ed74bd907ede4fa9d19))
* **data:** add synthetic_multiview and a box drawing script ([#54](https://github.com/claudiu-decean/omni_vision/issues/54)) ([bda4d00](https://github.com/claudiu-decean/omni_vision/commit/bda4d0037ec1005e4857e2e75c066a89a6c45120))
* **data:** add the nuscenes_multiview dataset ([#53](https://github.com/claudiu-decean/omni_vision/issues/53)) ([120d581](https://github.com/claudiu-decean/omni_vision/commit/120d5819eaa1356cef8fcf97ad1c2c4a4c0e4285))
* **data:** image-folder dataset and Waymo stub ([#28](https://github.com/claudiu-decean/omni_vision/issues/28)) ([8deca3b](https://github.com/claudiu-decean/omni_vision/commit/8deca3be5e9af9492a412c5dec5efc193cab4a3f))
* **data:** nuScenes camera reader, transforms and download script ([#27](https://github.com/claudiu-decean/omni_vision/issues/27)) ([8433448](https://github.com/claudiu-decean/omni_vision/commit/843344880da5154082d36206a169dc6ad5d739df))
* **device:** device and precision layer for CUDA, MPS and CPU ([#23](https://github.com/claudiu-decean/omni_vision/issues/23)) ([5c480fc](https://github.com/claudiu-decean/omni_vision/commit/5c480fcb08a1ddd9301195c16b2212efa2a93a89))
* **eval:** teacher agreement, zero-shot and PCA evaluation CLI ([#33](https://github.com/claudiu-decean/omni_vision/issues/33)) ([fb6e9e4](https://github.com/claudiu-decean/omni_vision/commit/fb6e9e4502d384c89584687faff7eee50a376de7))
* **export:** ONNX and CoreML export with parity checks ([#26](https://github.com/claudiu-decean/omni_vision/issues/26)) ([0a39ff2](https://github.com/claudiu-decean/omni_vision/commit/0a39ff2d93fd90ed3c4782f25ab0dd2e63ab73d1))
* **model:** losses, image encoder, FPN-lite neck, fusion and distill task ([#19](https://github.com/claudiu-decean/omni_vision/issues/19)) ([ffe6060](https://github.com/claudiu-decean/omni_vision/commit/ffe60606156dcf54d79fa9f06e939e88e3ede7db))
* **model:** OmniModel, dummy_lidar, synthetic data, tiny teacher and teacher provider ([#20](https://github.com/claudiu-decean/omni_vision/issues/20)) ([6447fed](https://github.com/claudiu-decean/omni_vision/commit/6447fed3eb31ca6660490cc48c32504667c01c57))
* **pipeline:** describe stages in YAML and check them before training ([#56](https://github.com/claudiu-decean/omni_vision/issues/56)) ([eea6f1d](https://github.com/claudiu-decean/omni_vision/commit/eea6f1d00c4f135be0df252cacce07ec13f83f28))
* **pipeline:** try each stage's settings and remember what a checkpoint was trained on ([#57](https://github.com/claudiu-decean/omni_vision/issues/57)) ([1316779](https://github.com/claudiu-decean/omni_vision/commit/13167797fe9620ba9f26f2ca292a68dcb7d8cfaa))
* **poc:** train-poc target, run docs and cloud GPU runbook ([#34](https://github.com/claudiu-decean/omni_vision/issues/34)) ([e691bdb](https://github.com/claudiu-decean/omni_vision/commit/e691bdb22df53a1f652afb55c32f11126f6968da))
* **teachers:** DINOv3 and SigLIP2 teachers through transformers ([#25](https://github.com/claudiu-decean/omni_vision/issues/25)) ([ce500af](https://github.com/claudiu-decean/omni_vision/commit/ce500aff484606280570d9fd2c41c6f637bc0e86))
* **tracking:** MLflow and W&B loggers, redaction, checkpoints and resume ([#29](https://github.com/claudiu-decean/omni_vision/issues/29)) ([abc45f4](https://github.com/claudiu-decean/omni_vision/commit/abc45f4a6acaf5cc8a66de85523dc9be7aae948c))
* **training:** start modules from a checkpoint and freeze them ([#55](https://github.com/claudiu-decean/omni_vision/issues/55)) ([78dc112](https://github.com/claudiu-decean/omni_vision/commit/78dc1121a188ecd1982b08a47909be7240cf0081))
* **train:** OmniLightningModule, train CLI and 50-step convergence test ([#21](https://github.com/claudiu-decean/omni_vision/issues/21)) ([3e68b3e](https://github.com/claudiu-decean/omni_vision/commit/3e68b3ec68525af3aa2a55a00479a2796af04749))
* **train:** student EMA, PCA images and non-finite loss guard ([#31](https://github.com/claudiu-decean/omni_vision/issues/31)) ([2c2ce9a](https://github.com/claudiu-decean/omni_vision/commit/2c2ce9ad9d52a0848163abc6ced88241cf789820))


### Bug Fixes

* **core:** address the agent review of the component contracts ([#51](https://github.com/claudiu-decean/omni_vision/issues/51)) ([012e2e0](https://github.com/claudiu-decean/omni_vision/commit/012e2e08f189550b88be38b47f2778dd4b84eafb))
* **device:** train in full precision on MPS ([#30](https://github.com/claudiu-decean/omni_vision/issues/30)) ([88ed306](https://github.com/claudiu-decean/omni_vision/commit/88ed30680958169064fbb29683361db9bf324054))


### Documentation

* plan revision 2 for the remaining PoC work (T3-T10) ([#22](https://github.com/claudiu-decean/omni_vision/issues/22)) ([0d40ea1](https://github.com/claudiu-decean/omni_vision/commit/0d40ea19ad5a33bd2bf3ac78165198facf0cc6db))
* plan revision 3 for the remaining PoC work (T4-T10) ([#24](https://github.com/claudiu-decean/omni_vision/issues/24)) ([1d0ad69](https://github.com/claudiu-decean/omni_vision/commit/1d0ad6918a6335e1a82a1a3dc6eb2dc8a2652db8))
* **spec:** plan the staged BEVFormer v2 pipeline ([#48](https://github.com/claudiu-decean/omni_vision/issues/48)) ([387e099](https://github.com/claudiu-decean/omni_vision/commit/387e099053c473e1a071d6b22bd1ee05a097ffff))
* **spec:** record Semgrep as a required check ([#35](https://github.com/claudiu-decean/omni_vision/issues/35)) ([075947f](https://github.com/claudiu-decean/omni_vision/commit/075947f618976ef081bcdbaf3b0503217174ca90))

## Changelog

All notable changes are documented here. This file is maintained by
release-please from Conventional Commits.
