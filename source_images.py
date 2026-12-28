"""Resolve real images inside one MaiBot chat; never turn descriptions into inputs."""
import base64
import hashlib
import io
import re
import time
import warnings
from collections import OrderedDict

from PIL import Image
try:
    from .resource_budget import image_work
    from .result_images import validate_gif
except ImportError:  # Standalone offline tests.
    from resource_budget import image_work
    from result_images import validate_gif

MAX_BYTES = 10 * 1024 * 1024
MAX_IMAGES = 4
MAX_PIXELS = 40_000_000


class MissingSourceImages(ValueError):
    """A valid lookup has no readable source; not a decode/limit failure."""


class ContextImageUnavailable(ValueError):
    """The host did not resolve an ordinary image in this context."""


NO_MEDIA = '所选消息本身没有图片或表情包，请将 source_message_id 改为原图或表情包所在消息的 ID。'


async def resolve_context_image(ctx, stream_id, source_id, index=0, *, expected_hash=None):
    """One explicitly selected context image; never substitute another index."""
    if not stream_id or not isinstance(source_id, str) or not source_id.strip():
        raise ValueError('上下文取图需要当前聊天和真实图片来源编号')
    if type(index) is not int or index < 0:
        raise ValueError('source_image_index 必须是非负整数，从 0 开始')
    result = await ctx.call_capability('maisaka.context.resolve_image',
                                       stream_id=stream_id, source_id=source_id.strip(), index=index)
    if isinstance(result, dict) and result.get('success') is False:
        raise ContextImageUnavailable('上下文图片不可读取，请补发或改用真实消息 ID')
    if not isinstance(result, dict) or result.get('success') is not True:
        raise ValueError('上下文图片不可读取，请补发或改用真实消息 ID')
    image = result.get('image')
    if not isinstance(image, dict):
        raise ValueError('宿主未返回上下文图片字节')
    if expected_hash and image.get('binary_hash') != expected_hash:
        raise ValueError('上下文图片与所选消息不一致，请重新选择原图。')
    # Reuse the same bounded Base64, pixel, format and animation validation.
    images = await image_work(extract, {'message_segments': [dict(image, type='image')]})
    if len(images) != 1:
        raise ValueError('宿主未返回一张可读取的上下文图片')
    return images


async def resolve_edit_images(ctx, stream_id, source_id='', current=None, cache=None, index=None):
    if index is not None:
        # Explicit selection is authoritative: an invalid index must not turn
        # into all images / another cached picture / a quote fallback.
        try:
            return await resolve_context_image(ctx, stream_id, source_id, index)
        except ContextImageUnavailable:
            mid = source_id.strip()
            if index != 0 or mid.startswith('tool_result:'):
                raise
            # The host indexes ImageComponent only. A single sticker can be
            # position zero only when this exact message has no ordinary image.
            msg = await fetch_message(ctx, stream_id, mid)
            if msg is None:
                raise
            parts = segments(msg)
            media = [s for s in parts if s.get('type') in ('image', 'emoji')]
            if not media and parts:
                raise ValueError(NO_MEDIA) from None
            if len(media) != 1 or media[0]['type'] != 'emoji':
                raise
            return await read_message_media(ctx, stream_id, msg, cache, selected=True)
    try:
        return await resolve_images(ctx, stream_id, source_id, current, cache)
    except MissingSourceImages:
        if not source_id:
            raise  # Commands preserve their current-message/quote semantics.
        # Short aliases and tool media IDs do not necessarily exist in the DB.
        # Preserve legacy all-image/sticker/quote behaviour when it succeeds.
        return await resolve_context_image(ctx, stream_id, source_id)


class ImageCache:
    def __init__(self):
        self.entries = OrderedDict()

    def prune(self):
        now = time.monotonic()
        for key, (expires, _) in list(self.entries.items()):
            if expires <= now:
                del self.entries[key]
        total = sum(sum(map(len, images)) for _, images in self.entries.values())
        while self.entries and (total > 32 * 1024 * 1024 or len(self.entries) > 40):
            _, (_, images) = self.entries.popitem(last=False)
            total -= sum(map(len, images))

    def put(self, stream, message, images=None):
        mid = str(message.get('message_id') or '')
        images = extract(message) if images is None else images
        if mid and images:
            # Quote traversal appends to the caller's list after caching.
            self.entries[(stream, mid)] = (time.monotonic() + 1800, list(images))
            self.entries.move_to_end((stream, mid))
        self.prune()

    def get(self, stream, mid):
        self.prune()
        return list(self.entries.get((stream, mid), (0, []))[1])


def mime_type(data):
    if data.startswith((b'GIF87a', b'GIF89a')):
        return 'image/gif'
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        return 'image/webp'
    raise ValueError('源图需要 PNG、JPEG、WebP 或 GIF 格式')


def normalize_source_image(data):
    """Validate image/sticker pixels; preserve fully validated GIF bytes.

    Never interpret emoji descriptions, Unicode faces or QQ face IDs as images.
    Other animations still use their first frame (skip APNG's separate poster).
    """
    if not data or len(data) > MAX_BYTES:
        raise ValueError('单张源图不能为空或超过 10 MiB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {'PNG', 'JPEG', 'WEBP', 'GIF'}:
                    raise ValueError('源图需要 PNG、JPEG、WebP 或 GIF 格式')
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError('源图不能超过 4000 万像素')
                if image.format == 'GIF':
                    validate_gif(data, image)
                    return data
                if getattr(image, 'is_animated', False):
                    image.seek(1 if image.format == 'PNG' and image.info.get('default_image') else 0)
                    output = io.BytesIO()
                    image.convert('RGBA').save(output, format='PNG')
                    result = output.getvalue()
                    if len(result) > MAX_BYTES:
                        raise ValueError('动图首帧转换后超过 10 MiB')
                    return result
                image.load()  # verify() alone does not decode JPEG pixels.
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
                return data
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError('原始图片无效或无法解码') from exc


def unwrap(value):
    if isinstance(value, list):
        return [m for v in value for m in unwrap(v)]
    if not isinstance(value, dict):
        return []
    if 'message_segments' in value or 'raw_message' in value:
        return [value]
    for key in ('message', 'messages', 'result'):
        if key in value:
            return unwrap(value[key])
    return []


def segments(message):
    return [s for key in ('message_segments', 'raw_message')
            for s in (message.get(key) or []) if isinstance(s, dict)]


async def fetch_message(ctx, stream_id, mid):
    if not stream_id or not mid:
        raise ValueError('取图需要当前聊天和消息 ID')
    result = await ctx.call_capability('message.get_by_id', chat_id=stream_id,
                                       message_id=mid, include_binary_data=True)
    if isinstance(result, dict) and result.get('success') is False:
        raise ValueError('宿主读取消息失败')
    messages = unwrap(result)
    if not messages:
        return None
    msg = messages[0]
    if len(messages) != 1 or msg.get('message_id') != mid or msg.get('session_id', stream_id) != stream_id:
        raise ValueError('宿主返回的消息与指定聊天或消息 ID 不一致')
    return msg


def inline_data(segment):
    for source in (segment, segment.get('data')):
        if isinstance(source, dict):
            for key in ('binary_data_base64', 'base64', 'image_base64', 'file_base64'):
                if source.get(key):
                    return source[key]
    return None


def decode_source(raw, expected_hash=None):
    if not isinstance(raw, str) or not raw:
        raise ValueError('源图数据为空或格式错误')
    if len(raw) > MAX_BYTES * 4 // 3 + 1024:
        raise ValueError('单张源图不能超过 10 MiB')
    if raw.startswith('data:image/'):
        raw = raw.split(',', 1)[-1]
    data = base64.b64decode(''.join(raw.split()), validate=True)
    # Compare original bytes before animated WebP/APNG first-frame conversion.
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError('表情包原图与消息摘要不一致')
    return normalize_source_image(data)


def add_image(images, data):
    if data not in images:
        if len(images) >= MAX_IMAGES:
            raise ValueError('一次最多使用 4 张源图')
        images.append(data)


def extract(message):
    images = []
    for segment in segments(message):
        if segment.get('type') not in ('image', 'emoji'):
            continue
        raw = inline_data(segment)
        if raw:
            add_image(images, decode_source(raw))
    return images


def cached_by_hash(images):
    return {hashlib.sha256(image).hexdigest(): image for image in images}


async def read_sticker(ctx, digest: str) -> bytes:
    result = await ctx.call_capability('emoji.get_by_hash', hash=digest)
    if not isinstance(result, dict) or result.get('success') is not True:
        raise ValueError('宿主读取表情包失败。')
    item = result.get('emoji')
    if not isinstance(item, dict) or item.get('hash') != digest:
        raise ValueError('宿主未提供匹配的表情包原图，请重新发送为普通图片。')
    return await image_work(decode_source, item.get('base64'), digest)


async def read_message_media(ctx, stream_id, msg, cache, *, selected=False):
    """Only called for the exact message returned by the chat-scoped host lookup."""
    mid = msg['message_id']
    media = [s for s in segments(msg) if s.get('type') in ('image', 'emoji')]
    cached = cache.get(stream_id, mid) if cache else []
    known = await image_work(cached_by_hash, cached) if cached and any(not inline_data(s) for s in media) else {}
    images = []
    image_index = 0
    for part in media:
        kind = part['type']
        raw = inline_data(part)
        digest = part.get('hash')
        if raw:
            data = await image_work(decode_source, raw)
        elif not selected and not digest and len(media) == len(cached) == 1:
            # Legacy unindexed messages may have neither inline bytes nor a hash.
            data = cached[0]
        elif not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('消息缺少可核对的原图摘要，请重新发送图片或表情包。')
        elif digest in known:
            data = known[digest]
        elif kind == 'emoji':
            # Never accept a hash from tool arguments, a description or a quote stub.
            if msg.get('session_id') != stream_id:
                raise ValueError('无法核实表情包所属聊天。')
            data = await read_sticker(ctx, digest)
            known[digest] = data
        else:
            # Host indices count ordinary images only, including inline ones.
            data, = await resolve_context_image(ctx, stream_id, mid, image_index, expected_hash=digest)
        add_image(images, data)
        if kind == 'image':
            image_index += 1
    return images


async def resolve_images(ctx, stream_id, message_id='', current=None, cache=None):
    seen = set()
    own_images = {}

    async def lookup(mid, depth=0):
        mid = str(mid or '').strip()
        if not mid or mid in seen or depth > 2:
            return []
        if len(seen) >= 16:
            raise ValueError('引用消息过多，一次最多读取 16 条消息')
        seen.add(mid)
        cached = cache.get(stream_id, mid) if cache else []
        try:
            msg = await fetch_message(ctx, stream_id, mid)
        except RuntimeError:
            if cached:
                return list(cached)  # Only this chat's exact message cache.
            raise
        images = await collect(msg, depth) if msg else list(cached)
        if not images and message_id and depth == 0 and msg:
            parts = segments(msg)
            if parts and not any(s.get('type') in ('image', 'emoji') for s in parts):
                raise ValueError(NO_MEDIA)
        if len(images) > MAX_IMAGES:
            raise ValueError('一次最多使用 4 张源图')
        return images

    async def collect(message, depth=0, authoritative=True):
        mid = str(message.get('message_id') or '')
        if not authoritative and mid in own_images:
            images = list(own_images[mid])
        else:
            images = (await read_message_media(ctx, stream_id, message, cache) if authoritative
                      else await image_work(extract, message))
            if images:
                # Host may have compressed the image since the receive hook.
                # Prefer fresh bytes rather than supplying two versions.
                if authoritative and mid:
                    own_images[mid] = list(images)
                    if cache:
                        cache.put(stream_id, message, images=images)
            elif cache and not authoritative:
                images = cache.get(stream_id, mid)
        refs = [message.get(k) for k in ('reply_to', 'reply_message_id', 'quote_message_id', 'quoted_message_id')]
        for key in ('reply', 'quote', 'quoted_message'):
            ref = message.get(key)
            if isinstance(ref, dict):
                ref = ref.get('message_id') or ref.get('id') or ref.get('target_message_id')
            refs.append(ref)
        for segment in segments(message):
            if segment.get('type') in ('reply', 'quote'):
                data = segment.get('data')
                refs.append((data.get('message_id') or data.get('id') or data.get('target_message_id')) if isinstance(data, dict) else data)
        for ref in refs:
            if isinstance(ref, (str, int)):
                for image in await lookup(ref, depth + 1):
                    add_image(images, image)
        return images

    # Explicit IDs must not silently fall back to unrelated recent pictures.
    if message_id:
        images = await lookup(message_id)
    elif isinstance(current, dict):
        # Restore this message before collecting its quotes. A successful quote
        # must not suppress retrieval of the stripped current image.
        images = await lookup(current.get('message_id'))
        for image in await collect(current, authoritative=False):
            add_image(images, image)
    else:
        images = []
    if len(images) > MAX_IMAGES:
        raise ValueError('一次最多使用 4 张源图')
    if not images:
        raise MissingSourceImages('指定消息或引用里没有可读取的图片或表情包原图。请重新发送图片/表情包，并引用它使用 /draw edit <修改要求>')
    return images
