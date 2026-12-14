#!/usr/bin/env python3
"""Persistent, isolated SAM3 LoRA inference worker. No ISAT/Qt imports."""
import argparse
import contextlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

PREFIX = '@@ISAT_SAM3@@'


def send(message):
    print(PREFIX + json.dumps(message, ensure_ascii=False), flush=True)


def model_key(request):
    keys = ('repo', 'config', 'checkpoint', 'adapter', 'sdpa_patch')
    result = []
    for key in keys:
        path = Path(request[key]).resolve(strict=True)
        stat = path.stat()
        result.append((str(path),) if key == 'repo' else (str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(result) + (request['device'],)


class Engine:
    def __init__(self, request):
        started = time.monotonic()
        self.key = model_key(request)
        repo = Path(request['repo']).resolve(strict=True)
        config = Path(request['config']).resolve(strict=True)
        checkpoint = Path(request['checkpoint']).resolve(strict=True)
        adapter_path = Path(request['adapter']).resolve(strict=True)
        sdpa_path = Path(request['sdpa_patch']).resolve(strict=True)
        self.device = request['device']
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('Unsupported device')
        sys.path.insert(0, str(repo))
        import torch
        import yaml
        self.torch = torch
        if self.device == 'cpu':
            torch.set_num_threads(int(request.get('threads', 4)))
            torch.Tensor.pin_memory = lambda self, *a, **kw: self
            import sam3.model_builder as builder
            from sam3.model.decoder import TransformerDecoder
            pos = builder._create_position_encoding
            builder._create_position_encoding = lambda precompute_resolution=None: pos(precompute_resolution=None)
            coords = TransformerDecoder._get_coords
            TransformerDecoder._get_coords = staticmethod(lambda h, w, device: coords(h, w, 'cpu' if str(device) == 'cuda' else device))
        else:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA 不可用')
            import sam3.model_builder as builder
        import lora_layers
        spec = importlib.util.spec_from_file_location('isat_sam3_sdpa_patch', str(sdpa_path))
        if spec is None or spec.loader is None:
            raise RuntimeError('无法载入 SDPA 适配文件')
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        patch.install()
        from sam3.model.sam3_image_processor import Sam3Processor
        cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
        print('正在构建 SAM3 和加载基础权重…', flush=True)
        model = builder.build_sam3_image_model(
            bpe_path=str(repo / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
            device='cpu', eval_mode=False, checkpoint_path=None,
            load_from_HF=False, enable_inst_interactivity=False, compile=False)
        base = torch.load(str(checkpoint), map_location='cpu', weights_only=True, mmap=True)
        if isinstance(base, dict) and isinstance(base.get('model'), dict):
            base = base['model']
        state = {k[len('detector.'):]: v for k, v in base.items() if k.startswith('detector.')}
        expected = model.state_dict()
        missing = set(expected) - set(state)
        bad = [k for k in set(expected) & set(state) if expected[k].shape != state[k].shape]
        if missing or bad:
            raise RuntimeError('基础权重不匹配: missing={}, shape={}'.format(len(missing), len(bad)))
        model.load_state_dict(state, strict=False)
        del state, expected, base
        model = lora_layers.apply_lora_to_model(model, lora_layers.LoRAConfig(**cfg['lora']))
        adapter = torch.load(str(adapter_path), map_location='cpu', weights_only=True)
        if not isinstance(adapter, dict):
            raise RuntimeError('LoRA 文件必须为增量 state_dict；不能使用训练恢复文件')
        model_state = model.state_dict()
        expected_lora = {k for k in model_state if 'lora_' in k}
        if set(adapter) != expected_lora:
            raise RuntimeError('LoRA 键不匹配: 缺少 {}, 多出 {}'.format(len(expected_lora-set(adapter)), len(set(adapter)-expected_lora)))
        mismatch = [k for k, v in adapter.items() if v.shape != model_state[k].shape or not torch.isfinite(v).all()]
        if mismatch:
            raise RuntimeError('LoRA 形状不符或非有限: ' + repr(mismatch[:5]))
        result = model.load_state_dict(adapter, strict=False)
        if result.unexpected_keys or any(not torch.equal(v, model.state_dict()[k]) for k, v in adapter.items()):
            raise RuntimeError('LoRA 参数重载核验失败')
        self.adapter_keys = len(adapter)
        del adapter, model_state
        self.model = model.eval().to(self.device)
        self.processor = Sam3Processor(self.model, resolution=1008, device=self.device, confidence_threshold=float(request['confidence']))
        print('模型加载完成，耗时 {:.2f} 秒'.format(time.monotonic() - started), flush=True)

    def predict(self, request, output):
        import numpy as np
        from PIL import Image
        torch = self.torch
        started = time.monotonic()
        image_path = Path(request['image']).resolve(strict=True)
        expected = request['image_stat']
        current = image_path.stat()
        if current.st_size != expected['size'] or current.st_mtime_ns != expected['mtime_ns']:
            raise RuntimeError('图片文件在提交请求后发生变化')
        self.processor.confidence_threshold = float(request['confidence'])
        original = Image.open(image_path).convert('RGB')
        full_size = list(original.size)
        original.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        arrays, predictions = {}, []
        precision = torch.autocast('cuda', dtype=torch.bfloat16) if self.device == 'cuda' else contextlib.nullcontext()
        with torch.inference_mode(), precision:
            image_state = self.processor.set_image(original)
            for index, entry in enumerate(request['queries']):
                self.processor.reset_all_prompts(image_state)
                image_state = self.processor.set_text_prompt(prompt=entry['prompt'], state=image_state)
                masks = image_state['masks'].squeeze(1).detach().cpu().numpy().astype(np.uint8)
                scores = image_state['scores'].detach().float().cpu().numpy().reshape(-1)
                if len(masks) != len(scores) or not np.isfinite(scores).all():
                    raise RuntimeError('预测结果数量或置信度无效')
                limit = int(request.get('max_per_class', 200))
                order = np.argsort(-scores)[:limit]
                arrays['masks_{}'.format(index)] = masks[order]
                arrays['scores_{}'.format(index)] = scores[order]
                predictions.append({'category': entry['category'], 'prompt': entry['prompt'],
                                    'count': int(len(order)), 'returned_before_limit': int(len(scores))})
                print('{}: {}'.format(entry['category'], len(order)), flush=True)
        after = image_path.stat()
        if after.st_size != expected['size'] or after.st_mtime_ns != expected['mtime_ns']:
            raise RuntimeError('图片在推理期间发生变化')
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(output / 'predictions.npz'), **arrays)
        meta = {'image': str(image_path), 'image_stat': expected, 'original_size': full_size,
                'inference_size': list(original.size), 'confidence': request['confidence'],
                'device': self.device, 'precision': 'BF16' if self.device == 'cuda' else 'FP32',
                'adapter': request['adapter'], 'adapter_keys': self.adapter_keys, 'predictions': predictions,
                'inference_seconds': time.monotonic() - started}
        (output / 'result.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--serve', action='store_true')
    args = parser.parse_args()
    if not args.serve:
        if not args.request or not args.output:
            parser.error('--request and --output are required without --serve')
        request = json.loads(args.request.read_text(encoding='utf-8'))
        Engine(request).predict(request, args.output)
        return
    engine = None
    send({'type': 'ready'})
    for line in sys.stdin:
        msg = {}
        try:
            msg = json.loads(line)
            if msg.get('command') == 'shutdown':
                break
            if msg.get('command') != 'predict':
                raise ValueError('unknown command')
            request = json.loads(Path(msg['request']).read_text(encoding='utf-8'))
            if engine is None:
                send({'type': 'loading', 'id': msg['id']})
                engine = Engine(request)
            elif engine.key != model_key(request):
                raise RuntimeError('模型配置发生变化，请重启推理进程')
            meta = engine.predict(request, Path(msg['output']))
            send({'type': 'result', 'id': msg['id'], 'inference_seconds': meta['inference_seconds']})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send({'type': 'error', 'id': msg.get('id'), 'message': str(exc)})


if __name__ == '__main__':
    main()
