"""Refresh gateway model options without changing selected models or credentials.

This used to live as a loose script under ``~/.config/agent-gateway`` on s1,
run hourly by a systemd timer, outside version control and outside this
package's tests. It is the client half of the gateway: the pool decides which
models exist, and this sync makes Codex, Claude, Grok and opencode offer
exactly those models, with the limits the gateway declares. Keeping it here
means it runs from the dedicated production checkout through
``scripts/gateway-task.sh --sync-client-catalog --apply`` like every other
gateway task, and a broken edit is caught by review instead of by a client
quietly offering a stale catalogue.

State stays where it was: ``client-catalog-sync-state.json``, the Codex
catalogue and ``client-backups/`` under the agent-gateway directory, which is
the ``--home`` the CLI passes. Only the code moved.
"""
import argparse
import copy
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, which the package still supports
    import tomli as tomllib  # type: ignore[import-not-found]
import urllib.error
import urllib.request

from .pool import feasible_output_cap

APPROVED_ORIGINS = ('http://127.0.0.1:4000', 'http://127.0.0.1:18400')
DEFAULT_PRICES_URL = 'https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json'


def load_origin(base):
    origin = json.loads((base / 'client-endpoint.json').read_text())['origin']
    if origin not in APPROVED_ORIGINS:
        raise ValueError('Client catalog endpoint must be an approved loopback gateway')
    return origin
ROUTER_DESCRIPTION = '요청 난도를 평가해 저비용 모델 또는 고성능 모델을 선택합니다. 분류 실패 시 기본 고성능 모델을 사용합니다.'

# Effort rungs a deployment can be sent, cheapest first. ``none`` is a real
# rung only where every deployment of the group proves it; Anthropic
# deployments accept ``minimal`` and still reject ``none``, so an inherited
# template level is never proof. ``ultra`` is a client-side delegation mode,
# not a reasoning_effort value sent to a deployment, so it is kept as the
# template spells it and never validated against a deployment ladder.
EFFORT_ORDER = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
EFFORT_FLAGS = {
    'none': 'supports_none_reasoning_effort',
    'minimal': 'supports_minimal_reasoning_effort',
    'low': 'supports_low_reasoning_effort',
    'xhigh': 'supports_xhigh_reasoning_effort',
    'max': 'supports_max_reasoning_effort',
}
LEVEL_DESCRIPTIONS = {
    'none': 'No reasoning',
    'minimal': 'Fastest responses with minimal reasoning',
    'low': 'Fast responses with lighter reasoning',
    'medium': 'Balances speed and reasoning depth for everyday tasks',
    'high': 'Greater reasoning depth for complex problems',
    'xhigh': 'Extra high reasoning depth for complex problems',
    'max': 'Maximum reasoning depth for the hardest problems',
}


def deployment_efforts(rows):
    """``{model: (supported rungs or None, declared default or None)}``.

    Support is the intersection across every deployment of the group,
    blocked ones included: a cooling deployment later serves the same
    published catalogue. A per-rung flag set false anywhere vetoes the
    rung; set true everywhere it proves a rung a ladder omitted. A group
    where no deployment declares a ladder is unknown (``None``), not
    proven to accept anything.
    """
    groups = {}
    for row in rows or []:
        if isinstance(row, dict) and isinstance(row.get('model_name'), str):
            groups.setdefault(row['model_name'], []).append(row.get('model_info') or {})
    found = {}
    for name, infos in groups.items():
        declared = None
        for info in infos:
            params = info.get('supported_openai_params')
            if info.get('supports_reasoning') is False:
                values = set()
            elif isinstance(params, list) and params and 'reasoning_effort' not in params:
                values = set()
            elif isinstance(info.get('reasoning_effort_levels'), list):
                values = {str(v) for v in info['reasoning_effort_levels'] if v}
            else:
                continue
            declared = values if declared is None else declared & values
        if declared is not None:
            for rung, flag in EFFORT_FLAGS.items():
                if any(info.get(flag) is False for info in infos):
                    declared.discard(rung)
                elif declared and all(info.get(flag) is True for info in infos):
                    declared.add(rung)
            declared = [rung for rung in EFFORT_ORDER if rung in declared]
        defaults = {
            info.get('default_reasoning_effort') for info in infos
            if isinstance(info.get('default_reasoning_effort'), str)
        }
        found[name] = (declared, defaults.pop() if len(defaults) == 1 else None)
    return found


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n'


def get_json(url, key=None):
    # Never forward the host's inference credential to a redirect destination.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key} if key else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=30) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError('Catalog response is too large')
    return json.loads(data)


def positive(value):
    return value if type(value) is int and value > 0 else None


def rate(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def metadata_models(public, metadata, prices=None, deployments=None, routers=None):
    rows = public.get('data')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Refusing an empty or malformed public model list')
    models = {}
    for row in rows:
        name = row.get('id') if isinstance(row, dict) else None
        if not isinstance(name, str) or not name or len(name) > 256 or any(ord(c) < 32 for c in name):
            raise ValueError('Invalid public model ID')
        if name.startswith('__advisor_'):
            continue
        info = metadata.get(name, {})
        if not isinstance(info, dict):
            raise ValueError('Invalid model metadata')
        if info.get('mode', row.get('mode', 'chat')) not in ('chat', 'completion', 'responses'):
            continue
        pricing_key = info.get('pricing_key', name)
        price = (prices or {}).get(pricing_key, {})
        if not isinstance(price, dict):
            price = {}
        efforts, default_effort = (deployments or {}).get(name, (None, None))
        if efforts is None and isinstance(info.get('reasoning_effort_levels'), list):
            efforts = [rung for rung in EFFORT_ORDER
                       if rung in info['reasoning_effort_levels']]
        if default_effort is None and isinstance(info.get('default_reasoning_effort'), str):
            default_effort = info['default_reasoning_effort']
        models[name] = {
            'name': name,
            'router': info.get('router') is True or name in (routers or ()),
            'efforts': efforts,
            'default_effort': default_effort,
            'context': positive(row.get('max_input_tokens', info.get('context'))),
            # Never advertise an output window equal to the whole context:
            # clients copy it into max_tokens and the provider rejects
            # input plus output above the total context.
            'output': feasible_output_cap(
                positive(row.get('max_input_tokens', info.get('context'))),
                positive(row.get('max_output_tokens', info.get('output'))),
            ),
            'reasoning': info.get('reasoning') if type(info.get('reasoning')) is bool else None,
            'input_price': rate(price.get('input_cost_per_token', info.get('input_price'))),
            'output_price': rate(price.get('output_cost_per_token', info.get('output_price'))),
            'description': info.get('description') if isinstance(info.get('description'), str) else '',
            'behaves_as': info.get('behaves_as') if isinstance(info.get('behaves_as'), str) else None,
        }
    if not models:
        raise ValueError('Refusing a catalog with no text models')
    for info in models.values():
        if info['router']:
            # A router has no price of its own and advertises only the
            # guaranteed minimum window unless metadata declares otherwise.
            info.update(context=info['context'] or 500000,
                        output=info['output'] or 128000,
                        input_price=None, output_price=None,
                        description=info['description'] or ROUTER_DESCRIPTION)
    return models


def description(name, info):
    if info.get('router'):
        return info.get('description') or ROUTER_DESCRIPTION
    parts = []
    text = info.get('description', '').strip()
    # Older catalogs used private route IDs as descriptions, not user descriptions.
    if text and not re.fullmatch(r'(?:devin|openai|anthropic|cursor)/\S+', text):
        parts.append(text)
    if info.get('reasoning') is True:
        parts.append('추론 지원')
    if info.get('context'):
        parts.append(f"입력 한도 {info['context']:,}토큰")
    if info.get('output'):
        parts.append(f"출력 한도 {info['output']:,}토큰")
    if info.get('input_price') is not None and info.get('output_price') is not None:
        parts.append(f"API 100만 토큰당 입력 ${info['input_price'] * 1000000:g} · 출력 ${info['output_price'] * 1000000:g}")
    return ' · '.join(parts) or '입력·출력 한도와 API 요금은 아직 확인되지 않았습니다.'


def retained_names(state, current):
    misses = dict(state.get('misses', {}))
    retained = set()
    for name in state.get('owned', []):
        misses[name] = 0 if name in current else misses.get(name, 0) + 1
        if misses[name] < 3:
            retained.add(name)
    return retained, misses


def top_toml(text, name, value):
    match = re.search(r'(?m)^[ \t]*\[', text)
    root, rest = (text[:match.start()], text[match.start():]) if match else (text, '')
    line = name + ' = ' + json.dumps(value)
    pattern = r'(?m)^' + re.escape(name) + r'\s*=.*$'
    root = re.sub(pattern, lambda _: line, root) if re.search(pattern, root) else root.rstrip() + '\n' + line + '\n'
    return root.rstrip() + '\n\n' + rest


def _level_effort(level):
    return level.get('effort') if isinstance(level, dict) else level


def validated_levels(row, info):
    """Publish only effort levels every deployment of the model supports.

    A row that already offers levels offers exactly the proven set (plus
    the client-side ``ultra`` mode it inherited); a row that offers none
    gains none, so validation never invents a claim. When support is
    unknown the inherited levels stay, except ``none``, which is only
    ever published on proof. ``none`` that is also the model's declared
    default is labelled Default, because choosing it is choosing the
    deployment's own behaviour.
    """
    inherited = row.get('supported_reasoning_levels') or []
    supported = (info or {}).get('efforts')
    default_effort = (info or {}).get('default_effort')
    if supported is None:
        kept = [level for level in inherited if _level_effort(level) != 'none']
    elif not inherited:
        kept = []
    else:
        by_effort = {_level_effort(level): level for level in inherited}
        kept = []
        for rung in EFFORT_ORDER:
            if rung not in supported:
                continue
            level = by_effort.get(rung)
            if isinstance(level, dict):
                level = dict(level)
            else:
                level = {'effort': rung, 'description': LEVEL_DESCRIPTIONS[rung]}
            if rung == 'none' and default_effort == 'none':
                level['description'] = 'Default (no reasoning)'
            kept.append(level)
        if 'ultra' in by_effort:
            kept.append(by_effort['ultra'])
    row['supported_reasoning_levels'] = kept
    efforts = [_level_effort(level) for level in kept]
    current = row.get('default_reasoning_level')
    if current in efforts:
        pass
    elif default_effort in efforts:
        row['default_reasoning_level'] = default_effort
    else:
        plain = [effort for effort in efforts if effort != 'ultra']
        row['default_reasoning_level'] = plain[0] if plain else None
    return row


def codex_catalog(models, existing):
    by_name = {row['slug']: row for row in existing['models']}
    template = by_name.get('gpt-6.1-sol')
    if not isinstance(template, dict):
        raise ValueError('Verified gpt-6.1-sol Codex template is missing')
    result = []
    for name, info in sorted(models.items()):
        row = copy.deepcopy(by_name.get(name, template))
        row.update(slug=name, display_name=name, description=description(name, info))
        for field in ('context_window', 'max_context_window', 'max_tokens', 'auto_compact_token_limit'):
            row.pop(field, None)
        if info.get('context'):
            row.update(context_window=info['context'], max_context_window=info['context'])
        if info.get('output'):
            row['max_tokens'] = info['output']
        # Rates and promotional speed tiers cannot be inherited by virtual/new models.
        if info.get('router') or name not in by_name:
            for field in list(row):
                if 'price' in field or 'cost' in field:
                    row.pop(field)
            row.update(additional_speed_tiers=[], service_tiers=[], default_service_tier=None)
        if name not in by_name and not info.get('router'):
            row.update(input_modalities=['text'], supports_image_detail_original=False,
                       supports_parallel_tool_calls=False, supports_reasoning_effort_updates=False)
            if info.get('reasoning') is not True:
                row.update(supported_reasoning_levels=[], default_reasoning_level=None)
        validated_levels(row, info)
        result.append(row)
    return {'models': result}


def plan_sync(home, base, models, key, state, editor, origin, node='node', deployments=None):
    current = set(models)
    retained, misses = retained_names(state, current)
    owned = set(state.get('owned', []))
    retired = owned - retained - current
    desired = []
    catalog_path = base / 'client-codex-model-catalog.json'
    catalog = json.loads(catalog_path.read_text())
    template = state.get('codex_template') or next((row for row in catalog['models'] if row['slug'] == 'gpt-6.1-sol'), None)
    if not isinstance(template, dict):
        raise ValueError('Verified Codex template is missing')
    if not any(row['slug'] == 'gpt-6.1-sol' for row in catalog['models']):
        catalog['models'].append(template)
    # Keep managed rows during the two-observation grace period.
    grace = {}
    for row in catalog['models']:
        if row['slug'] in retained - current:
            efforts, default_effort = (deployments or {}).get(row['slug'], (None, None))
            grace[row['slug']] = validated_levels(
                row, {'efforts': efforts, 'default_effort': default_effort})
    new_catalog = codex_catalog(models, catalog)
    new_catalog['models'].extend(grace.values())
    desired.append((catalog_path, dump(new_catalog)))

    paths = {home / '.codex/config.toml'}
    for directory in (home / 'Library/Application Support/orca', home / 'Library/Application Support/Orca', home / '.config/orca'):
        paths.update(directory.glob('codex-*/home/config.toml'))
        paths.update(directory.glob('codex-runtime-home/home/config.toml'))
        paths.update(directory.glob('profiles/*/codex-*/home/config.toml'))
        paths.update(directory.glob('codex-accounts/*/home/config.toml'))
    seen_inodes = set()
    for path in sorted(paths):
        if path.exists():
            identity = (path.stat().st_dev, path.stat().st_ino)
            if identity in seen_inodes:
                continue
            seen_inodes.add(identity)
            text = path.read_text()
            parsed = tomllib.loads(text)
            if parsed.get('model_provider') != 'litellm':
                continue
            updated = top_toml(text, 'model_catalog_json', str(catalog_path))
            tomllib.loads(updated)
            desired.append((path, updated))

    path = home / '.claude/settings.json'
    if path.exists():
        settings = json.loads(path.read_text())
        picker = settings.setdefault('modelPicker', {'options': [], 'replaceBuiltInOptions': False})
        options = picker.setdefault('options', [])
        router_names = {name for name, info in models.items() if info.get('router')}
        retired_routers = set(state.get('routers') or ()) & retired
        picker_names = router_names | retired_routers
        if picker_names:
            options[:] = [row for row in options
                          if row.get('model') not in picker_names
                          and row.get('model') not in {name + '[1m]' for name in picker_names}]
            for name in sorted(router_names):
                option = {'model': name, 'label': name,
                          'description': description(name, models[name])}
                if models[name].get('behaves_as'):
                    option['behavesAs'] = models[name]['behaves_as']
                options.append(option)
        desired.append((path, dump(settings)))

    path = home / '.grok/config.toml'
    if path.exists():
        text = path.read_text()
        parsed = tomllib.loads(text)
        entries = parsed.get('model', {})
        for name in sorted(current | retired):
            label = 'litellm/' + name
            pattern = r'(?ms)^\[model\.' + re.escape(json.dumps(label)) + r'\]\s*\n.*?(?=^\[|\Z)'
            match = re.search(pattern, text)
            if name in retired:
                text = re.sub(pattern, '', text)
                continue
            info = models[name]
            if match:
                block = match[0]
                fields = {'name': name}
                if info['context']:
                    fields['context_window'] = info['context']
                else:
                    block = re.sub(r'(?m)^context_window\s*=.*\n?', '', block)
                for field, value in fields.items():
                    line = field + ' = ' + json.dumps(value, ensure_ascii=False)
                    regex = r'(?m)^' + re.escape(field) + r'\s*=.*$'
                    block = re.sub(regex, lambda _: line, block) if re.search(regex, block) else block.rstrip() + '\n' + line + '\n'
                text = text[:match.start()] + block + text[match.end():]
            elif label not in entries:
                block = '\n'.join(['[model.' + json.dumps(label) + ']', 'model = ' + json.dumps(name),
                    'name = ' + json.dumps(name), 'base_url = ' + json.dumps(origin + '/v1'),
                    'api_key = ' + json.dumps(key), 'api_backend = "chat_completions"'])
                if info['context']:
                    block += '\ncontext_window = ' + str(info['context'])
                text = text.rstrip() + '\n\n' + block + '\n'
            else:
                raise ValueError('Unsupported Grok model table spelling; refusing duplicate tables')
        tomllib.loads(text)
        desired.append((path, text))

    path = home / '.config/opencode/opencode.jsonc'
    if path.exists():
        updates = [{'path': ['provider', 'litellm', 'models', name]} for name in sorted(retired)]
        for name, info in sorted(models.items()):
            model = {'name': name}
            if info['context'] and info['output']:
                model['limit'] = {'context': info['context'], 'input': info['context'], 'output': info['output']}
            if info['input_price'] is not None and info['output_price'] is not None:
                model['cost'] = {'input': info['input_price'] * 1000000, 'output': info['output_price'] * 1000000}
            for field in ('name', 'limit', 'cost'):
                update = {'path': ['provider', 'litellm', 'models', name, field]}
                if field in model:
                    update['value'] = model[field]
                updates.append(update)
        result = subprocess.run([str(node), str(editor)], input=dump({'text': path.read_text(), 'updates': updates}),
                                text=True, capture_output=True)
        if result.returncode:
            raise ValueError('JSONC editor failed; no client files were changed')
        desired.append((path, result.stdout))
    next_state = {'codex_template': template, 'routers': sorted({name for name, info in models.items() if info.get('router')} | (set(state.get('routers') or ()) & retained)), 'owned': sorted(current | retained), 'misses': {name: misses.get(name, 0) if name not in current else 0
                                                               for name in current | retained}}
    desired.append((base / 'client-catalog-sync-state.json', dump(next_state)))
    credentials_written = any(
        path.name == 'config.toml' and '.grok' in str(path)
        and ('api_key = ' + json.dumps(key)) in text
        and (not path.exists() or path.read_text() != text)
        for path, text in desired)
    return desired, credentials_written


def apply_plan(home, base, desired, dry_run):
    changes = [(path, text, path.read_bytes() if path.exists() else None) for path, text in desired
               if not path.exists() or path.read_text() != text]
    if not dry_run and changes:
        stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S.%f')
        backups = base / 'client-backups' / ('catalog-' + stamp)
        for path, text, old in changes:
            if path.is_symlink():
                raise ValueError('Refusing to replace a symlinked client configuration')
            if old is not None:
                try:
                    relative = path.relative_to(home)
                except ValueError:
                    relative = Path('state') / path.name
                backup = backups / relative
                backup.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.copy2(path, backup)
                backup.chmod(0o600)
        for path, text, old in changes:
            if (path.read_bytes() if path.exists() else None) != old:
                raise ValueError('Client configuration changed during synchronization; retry later')
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, temporary = tempfile.mkstemp(prefix='.catalog-', dir=path.parent)
            try:
                with os.fdopen(fd, 'w') as handle:
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return [str(path) for path, _, _ in changes]




def main(argv=None) -> int:
    """Sync client model catalogues; preview unless ``--apply`` is given.

    ``--home`` is the agent-gateway state directory (the same meaning it has
    for every other gateway task), and ``--user-home`` is whose client
    configurations are refreshed. The loose script this replaces wrote by
    default and previewed with ``--dry-run``; the package convention is the
    opposite, so the timer passes ``--apply`` explicitly.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='write changes (default: preview)')
    parser.add_argument('--dry-run', action='store_true', help='preview only, even with --apply')
    parser.add_argument('--home', type=Path, default=None,
                        help='agent-gateway state directory (default: <user-home>/.config/agent-gateway)')
    parser.add_argument('--user-home', type=Path, default=Path.home(),
                        help='whose client configurations to refresh')
    parser.add_argument('--prices-url', default=DEFAULT_PRICES_URL)
    parser.add_argument('--node', default=None, help='node executable for the JSONC editor')
    parser.add_argument('--editor', type=Path, default=None, help='JSONC editor script')
    args = parser.parse_args(argv)
    home = args.user_home.expanduser().resolve()
    base = (args.home or home / '.config/agent-gateway').expanduser().resolve()
    dry_run = args.dry_run or not args.apply
    editor = args.editor or base / 'config-editor/edit-jsonc.cjs'
    node = args.node or shutil.which('node') or str(
        base / 'clients/node-v24.19.0-linux-x64/bin/node')
    with (base / 'client-catalog-sync.lock').open('a') as lock:
        os.chmod(lock.name, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        origin = load_origin(base)
        key = (base / 'client.key').read_text().strip()
        public = get_json(origin + '/v1/models', key)
        metadata = json.loads((base / 'client-model-metadata.json').read_text())
        if not isinstance(metadata, dict):
            raise ValueError('Malformed client metadata catalog')
        if not args.prices_url.startswith('https://'):
            raise ValueError('Price catalog requires HTTPS')
        prices = get_json(args.prices_url)
        if not isinstance(prices, dict):
            raise ValueError('Malformed public price catalog')
        registry = get_json(origin + '/model/info', key)
        rows = registry.get('data') if isinstance(registry, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError('Refusing a catalog without deployment evidence')
        deployments = deployment_efforts(rows)
        from .limits import router_names
        models = metadata_models(public, metadata, prices, deployments,
                                 routers=router_names(rows))
        state_path = base / 'client-catalog-sync-state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        plan, credentials_written = plan_sync(home, base, models, key, state, editor, origin, node, deployments)
        changed = apply_plan(home, base, plan, dry_run)
        print(dump({'dry_run': dry_run, 'model_count': len(models), 'changed_files': changed,
                    'defaults_changed': False, 'credentials_changed': credentials_written and not dry_run}).strip())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
