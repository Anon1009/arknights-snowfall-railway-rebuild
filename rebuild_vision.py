"""Read the railway minigame HUD and drive its Windows client."""

import ctypes
import json
import math
import re
import time
from collections import Counter
from ctypes import wintypes
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageOps

from rebuild_app import asset_path


SIZE = (1440, 900)
BUTTONS = {"move": (1125, 758), "collect": (1307, 758), "combo": (1307, 758)}
STAGE_RULES_CLOSE = (732, 21)
END_ROUND = (1311, 589)
CONFIRM_DISCARD = (1085, 630)
CARD_SLOTS = tuple(range(84, 985, 100))
RESOURCE_NAMES = {"crystal": "结晶", "wood": "木材", "gear": "齿轮", "steel": "钢", "fire": "火"}


class RecognitionError(RuntimeError):
    pass


def content_box(image):
    """Locate the game rectangle inside a screenshot that may be letterboxed.

    The minigame lays its HUD out for a 16:10 canvas. Captures from other
    screens, recorders or ratios pad that canvas with bars; trimming them keeps
    every later coordinate in the same place as a native 16:10 capture.
    """
    width, height = image.size
    aspect = width / max(1, height)
    full = (0, 0, width, height)
    if 1.58 <= aspect <= 1.62:
        return full
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if aspect > 1.62:
        lines, limit = gray.T, width // 4
    else:
        lines, limit = gray, height // 4

    def bar(line):
        return line.max() < 40 and line.std() < 8

    start, end = 0, len(lines) - 1
    while start < limit and bar(lines[start]):
        start += 1
    while len(lines) - 1 - end < limit and end > start and bar(lines[end]):
        end -= 1
    if start == 0 and end == len(lines) - 1:
        return full
    if aspect > 1.62:
        box = (start, 0, end + 1, height)
    else:
        box = (0, start, width, end + 1)
    trimmed = (box[2] - box[0]) / max(1, box[3] - box[1])
    # Bars are only worth trusting when they restore the 16:10 canvas.
    return box if abs(trimmed - 1.6) <= 0.032 else full


class MoveUnavailable(RecognitionError):
    def __init__(self, frame):
        super().__init__("当前不能再次前进")
        self.frame = frame


class GatherUnavailable(RecognitionError):
    def __init__(self, frame):
        super().__init__("当前位置已耗尽")
        self.frame = frame


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t),
    ]


class Input(ctypes.Structure):
    _fields_ = [("kind", wintypes.DWORD), ("mouse", MouseInput)]


@dataclass(frozen=True)
class Card:
    value: int
    center: tuple[int, int]


@dataclass(frozen=True)
class Node:
    resource: str
    x: int
    y: int
    blocked: bool = False


@dataclass
class Frame:
    pixels: np.ndarray
    position: int
    cards: tuple[Card, ...]
    nodes: tuple[Node, ...]
    wide: bool

    @property
    def hand(self):
        return tuple(sorted(card.value for card in self.cards))

    @property
    def settled_cards(self):
        return len(self.cards) <= len(CARD_SLOTS) and all(
            abs(card.center[0] - slot) <= 14 for card, slot in zip(self.cards, CARD_SLOTS))


def same_layout(previous, current):
    return len(previous.nodes) == len(current.nodes) and all(
        a.resource == b.resource and math.hypot(a.x - b.x, a.y - b.y) <= 18
        for a, b in zip(previous.nodes, current.nodes)
    )


def same_map(previous, current):
    return same_layout(previous, current) and all(
        a.blocked == b.blocked for a, b in zip(previous.nodes, current.nodes)
    )


class Vision:
    def __init__(self):
        path = asset_path("rebuild_glyphs.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        round_data = data.pop("round")
        self.glyphs = {
            int(value): np.array([[cell == "1" for cell in row] for row in rows])
            for value, rows in data.items()
        }
        self.round_glyphs = {
            int(value): [np.array([[cell == "1" for cell in row] for row in rows]) for rows in samples]
            for value, samples in round_data.items()
        }
        round_font = ImageFont.truetype("BOD_R.TTF", 72)
        for value in range(10):
            canvas = Image.new("L", (80, 105))
            ImageDraw.Draw(canvas).text((5, 5), str(value), font=round_font, fill=255)
            self.round_glyphs.setdefault(value, []).append(
                self.normalize(np.asarray(canvas.crop(canvas.getbbox())) > 100)
            )
        # Game HUD samples at two thresholds, including narrow stroke variants.
        round_samples = {
            3: (
                "0fe03838f01ce00ee00ee00ee00ee00ef00ef00e000e000e000e001e001c001800600038001c000e000e000ef00ef00fe00fe00fe00ee00ef00ef01c3c3c1fe0",
                "07e03c38781c700e700e700e700e700f700f700f000f000e000e000e000c001800600038001c000e000e000e700f700ff00ff00ff00ff00e700e781e3e3c0ff0",
            ),
            4: ("003c007c007c007c00bc01bc013c013c033c023c023c043c0c3c0c3c083c103c103c103c303c203c603c403c403cc07cffff003c003c003c003c007c007e003e",),
            5: (
                "ffffe001e000e000e000e000e000e000e000e000e620f818f00ce0060006000700070007000700070007e007f007e007e007600760076006700e380c1c3803c0",
                "ffffe003e000e000e000e000e000e000e000e000e660f818f00cf0060006000700070007000700070007e007f007e007e007e007e0076006700e381c1ff807e0",
                "ffffe007e000e000e000e000e000e000e000e000f760fc18f00cf0060007000700070007000700070007e007f007f007e007e007e0077007700e381e1ffc0ff0",
            ),
            9: (
                "03c00038001c000e000e0006000600070007000f000f000f000f000f000f000f000f000f000f001f003f006f000ff00fe00fe00fe00ee00e700e701c3c7807e0",
                "07e01c38300c700e700e700e700f700f700f700f700ff00ff00ff00ff00ff00f700f700f700f380f1c3f07ef000f700f700f700f700f700e700e381c1ff807f0",
            ),
        }
        for digit, samples in round_samples.items():
            for sample in samples:
                ink = np.unpackbits(np.frombuffer(bytes.fromhex(sample), dtype=np.uint8))
                self.round_glyphs[digit].append(ink.reshape(32, 16).astype(bool))
        path = asset_path("rebuild_icons.json")
        icons = json.loads(path.read_text(encoding="utf-8"))
        self.discard_text = np.frombuffer(bytes.fromhex(icons.pop("discard_prompt")),
                                          dtype=np.uint8).reshape(19, 87) > 50
        self.icons = {
            RESOURCE_NAMES[key]: np.frombuffer(bytes.fromhex(raw), dtype=np.uint8).reshape(30, 30)
            for key, raw in icons.items()
        }
        self.hud_glyphs = {}
        for filename in ("arialbd.ttf", "segoeuib.ttf"):
            font = ImageFont.truetype(filename, 64)
            for char in "0123456789/":
                canvas = Image.new("L", (80, 90))
                ImageDraw.Draw(canvas).text((5, 5), char, font=font, fill=255)
                glyph = np.asarray(canvas.crop(canvas.getbbox())) > 100
                self.hud_glyphs.setdefault(char, []).append(self.normalize(glyph))

    @staticmethod
    def normalize(glyph):
        return cv2.resize(glyph.astype("uint8") * 255, (16, 32),
                          interpolation=cv2.INTER_AREA) > 95

    def hud_digits(self, mask, height, slash=False):
        _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        chars = []
        for index in sorted(range(1, len(boxes)), key=lambda i: boxes[i][0]):
            x, y, w, h, area = boxes[index]
            if h < height or area < 13:
                continue
            glyph = self.normalize(labels[y:y+h, x:x+w] == index)
            choices = sorted(
                (min(np.mean(glyph != template) for template in glyphs), char)
                for char, glyphs in self.hud_glyphs.items() if slash or char != "/"
            )
            distance, char = choices[0]
            if distance > 0.29 or choices[1][0] - distance < 0.015:
                raise RecognitionError("任务栏有无法可靠区分的数字")
            chars.append(char)
        return "".join(chars)

    def find_icons(self, pixels, box, size, threshold, limit=16):
        left, top, right, bottom = box
        gray = cv2.cvtColor(pixels[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
        width, height = size
        hits = []
        for resource, template in self.icons.items():
            scores = cv2.matchTemplate(gray, cv2.resize(template, size), cv2.TM_CCOEFF_NORMED)
            for _ in range(limit):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                hits.append((score, Node(resource, left+x+width//2, top+y+height//2)))
                scores[max(0, y-20):y+21, max(0, x-20):x+21] = -1
        nodes = []
        for _, node in sorted(hits, key=lambda hit: hit[0], reverse=True):
            if all(math.dist((node.x, node.y), (other.x, other.y)) > 24 for other in nodes):
                nodes.append(node)
        return nodes

    @staticmethod
    def exhaustion_marks(region):
        r, g, b = region.astype(np.int16).transpose(2, 0, 1)
        red = (r > 95) & (r - g > 32) & (r - b > 28)
        _, labels, boxes, _ = cv2.connectedComponentsWithStats(red.astype("uint8"))
        marks = []
        for index, (x, y, width, height, area) in enumerate(boxes[1:], 1):
            if not (23 <= width <= 53 and 18 <= height <= 50 and area >= 90):
                continue
            yy, xx = np.where(labels[y:y + height, x:x + width] == index)
            if np.corrcoef(xx, yy)[0, 1] >= 0.80:
                marks.append((int(x + width // 2), int(y + height // 2)))
        return red, marks

    def exhausted_nodes(self, region, left, top, size, plain_nodes):
        red, marks = self.exhaustion_marks(region)
        if not marks:
            return []
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.float32)
        templates = {name: cv2.resize(template, size).astype(np.float32)
                     for name, template in self.icons.items()}
        width, height = size
        box_kernel = np.ones((height, width), np.float32)

        def correlate(image, kernel):
            return cv2.matchTemplate(image, kernel, cv2.TM_CCORR)

        nodes = []
        for cx, cy in marks:
            x0, y0 = max(0, cx - width // 2 - 6), max(0, cy - height // 2 - 6)
            x1 = min(region.shape[1], cx + (width + 1) // 2 + 6)
            y1 = min(region.shape[0], cy + (height + 1) // 2 + 6)
            if x1 - x0 < width or y1 - y0 < height:
                raise RecognitionError("耗尽标记太靠近地图边缘，无法确认资源点")
            valid = (~red[y0:y1, x0:x1]).astype(np.float32)
            ink = gray[y0:y1, x0:x1] * valid
            count = np.maximum(correlate(valid, box_kernel), 1)
            ink_sum = correlate(ink, box_kernel)
            ink_var = correlate(ink**2, box_kernel) - ink_sum**2 / count
            ranked = []
            for resource, kernel in templates.items():
                kernel_sum = correlate(valid, kernel)
                kernel_var = correlate(valid, kernel**2) - kernel_sum**2 / count
                covariance = correlate(ink, kernel) - ink_sum * kernel_sum / count
                scores = covariance / np.sqrt(np.maximum(ink_var * kernel_var, 1))
                scores[count < 0.50 * box_kernel.size] = -1
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                ranked.append((score, resource, left + x0 + x + width // 2,
                               top + y0 + y + height // 2))
            best, second = sorted(ranked, reverse=True)[:2]
            score, resource, x, y = best
            if score < 0.83 or score - second[0] < 0.035:
                nearby = [node for node in plain_nodes
                          if math.dist((node.x, node.y), (left + cx, top + cy)) <= 10]
                if len(nearby) != 1:
                    raise RecognitionError("识别到耗尽标记，无法确认被遮住的资源图标")
                node = nearby[0]
                resource, x, y = node.resource, node.x, node.y
            nodes.append(Node(resource, x, y, True))
        return nodes

    def map_nodes(self, pixels, wide):
        left, top, right, bottom = 290, 210, 1060, 555
        size = (31, 36) if wide else (30, 30)
        nodes = self.find_icons(pixels, (left, top, right, bottom), size, 0.89)
        exhausted = self.exhausted_nodes(pixels[top:bottom, left:right], left, top, size, nodes)
        nodes = [node for node in nodes if all(
            math.dist((node.x, node.y), (mark.x, mark.y)) > 24 for mark in exhausted
        )] + exhausted
        if len(nodes) < 3:
            raise RecognitionError("没有读到完整的环形地图")
        cx = sum(node.x for node in nodes) / len(nodes)
        cy = sum(node.y for node in nodes) / len(nodes)
        nodes.sort(key=lambda node: math.atan2(node.y-cy, node.x-cx))
        start = max(range(len(nodes)), key=lambda index: nodes[index].x)
        nodes = nodes[start:] + nodes[:start]

        def length(route):
            return sum(math.dist((a.x, a.y), (b.x, b.y)) for a, b in zip(route, route[1:]+route[:1]))

        # A node can sit inside the angular position of its neighbor.
        while True:
            candidates = (
                nodes[:i] + nodes[i:j+1][::-1] + nodes[j+1:]
                for i in range(1, len(nodes)-1) for j in range(i+1, len(nodes))
            )
            best = min(candidates, key=length)
            if length(best) >= length(nodes) - 1:
                break
            nodes = best
        area = sum(a.x*b.y-b.x*a.y for a,b in zip(nodes,nodes[1:]+nodes[:1]))
        if area < 0:
            nodes[1:] = reversed(nodes[1:])
        return tuple(nodes)

    def read_round(self, frame):
        gray = cv2.cvtColor(frame.pixels, cv2.COLOR_RGB2GRAY)
        band = gray[416:467] if frame.wide else gray[506:560]

        def pair(left, right, min_height):
            votes = Counter()
            for threshold in (92, 111, 125):
                mask = band[:, left:right] < threshold
                _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
                components = sorted(
                    (box[0], index, box) for index, box in enumerate(boxes[1:], start=1)
                    if box[2] >= 3 and box[3] >= min_height and box[4] >= 32
                )
                for (_, first, a), (_, second, b) in zip(components, components[1:]):
                    if not (0 <= b[0] - a[0] - a[2] <= 14
                            and abs(a[1] - b[1]) <= 5
                            and abs(a[1] + a[3] - b[1] - b[3]) <= 5):
                        continue
                    digits = []
                    for index, (x, y, w, h, _) in ((first, a), (second, b)):
                        glyph = self.normalize(labels[y:y+h, x:x+w] == index)
                        best, alternative = sorted(
                            (min(np.mean(glyph != sample) for sample in templates), number)
                            for number, templates in self.round_glyphs.items()
                        )[:2]
                        if best[0] > 0.29 or alternative[0] - best[0] < 0.02:
                            break
                        digits.append(best[1])
                    if len(digits) == 2 and digits[0] != 0:
                        votes[10 * digits[0] + digits[1]] += 1
                        break
            best = votes.most_common(1)
            return best[0][0] if best and best[0][1] >= 2 else None

        def digit(left, right):
            distances = {value: 1.0 for value in self.round_glyphs if value}
            for threshold in (92, 111, 125):
                mask = band[:, left:right] < threshold
                _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
                candidates = [(area, index) for index, (_, _, w, h, area) in enumerate(boxes[1:], 1)
                              if h >= 20 and w >= 3]
                if not candidates:
                    continue
                primary = max(candidates)[1]
                x0, y0, width, height, _ = boxes[primary]
                mask = labels == primary
                # Thin strokes can split a single digit into multiple
                # components against the HUD's textured background.
                for index, (x1, y1, w, h, area) in enumerate(boxes[1:], 1):
                    overlap = min(x0 + width, x1 + w) - max(x0, x1)
                    gap = max(y0, y1) - min(y0 + height, y1 + h)
                    if index != primary and area >= 12 and h >= 4 and overlap * 2 >= min(width, w) and gap <= 3:
                        mask |= labels == index
                y, x = np.where(mask)
                if len(x) < 14:
                    continue
                glyph = self.normalize(mask[y.min():y.max()+1, x.min():x.max()+1])
                for value in distances:
                    templates = self.round_glyphs[value]
                    distances[value] = min(distances[value], *(np.mean(glyph != t) for t in templates))
            ranking = sorted(distances, key=distances.get)
            first, second = ranking[:2]
            if distances[first] > 0.30 or distances[second] - distances[first] < 0.028:
                raise RecognitionError("无法可靠读取回合数")
            return first

        current = pair(1248, 1310, 28) or digit(1278, 1310)
        total = pair(1318, 1356, 21) or digit(1318, 1337)
        if current > total:
            raise RecognitionError("识别出的回合数超出范围")
        return current, total

    def cards(self, pixels):
        strip = pixels[705:846, 35:CARD_SLOTS[-1] + 50].astype(np.int16)
        white = ((strip.min(axis=2) > 155) & (strip.max(axis=2) - strip.min(axis=2) < 54))
        joined = cv2.dilate(white.astype("uint8"), np.ones((5, 13), np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(joined)
        found = []
        for x, y, w, h, _ in boxes[1:]:
            if not (15 <= w <= 53 and 34 <= h <= 62):
                continue
            center = 35 + x + w // 2
            if min(abs(center - slot) for slot in CARD_SLOTS) > 14:
                continue
            # Digits are white on dark cards. Exclude snow and bright UI lettering.
            if np.median(strip[y:y+h, x:x+w].mean(axis=2)) > 115:
                continue
            yy, xx = np.where(white[y:y+h, x:x+w])
            if not len(xx):
                continue
            glyph = white[y+yy.min():y+yy.max()+1, x+xx.min():x+xx.max()+1]
            normalized = self.normalize(glyph)
            ranking = sorted(
                (np.mean(normalized != template), value)
                for value, template in self.glyphs.items()
            )
            distance, value = ranking[0]
            if distance > 0.25 or ranking[1][0] - distance < 0.035:
                raise RecognitionError("有手牌的点数无法可靠识别")
            found.append(Card(value, (center, 705 + y + h // 2)))
        return tuple(sorted(found, key=lambda card: card.center[0]))

    def read(self, image):
        box = content_box(image)
        if box != (0, 0, image.width, image.height):
            image = image.crop(box)
        # Wide screenshots can either letterbox the 16:10 canvas or stretch it.
        # Read the frame with each plausible mapping; the cards and the position
        # beam only line up for the one the client actually used.
        candidates = [(image, False)]
        if image.width / image.height > 1.85:
            candidates.append((image, True))
        if image.width / image.height > 2.05:
            side = round(image.width * 0.049)
            candidates.append((image.crop((side, 0, image.width-side, image.height)), True))
        error = None
        frames = []
        for candidate, wide in candidates:
            try:
                frames.append(self.read_frame(candidate, wide))
            except RecognitionError as exc:
                error = exc
        if len(frames) == 1:
            return frames[0]
        if frames:
            # Two layouts read cleanly, so the ratio alone cannot tell which one
            # the client used; guessing here would click with wrong coordinates.
            raise RecognitionError("画面比例无法确定布局，请把游戏窗口设成 16:10")
        raise error

    def read_frame(self, image, wide):
        pixels = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
        if self.stage_rules_panel(pixels):
            raise RecognitionError("场地规则说明还在遮挡地图")
        if self.discard_prompt(pixels):
            raise RecognitionError("画面仍停在确认放弃手牌的弹窗")
        nodes = self.map_nodes(pixels, wide)
        scores = []
        for index, node in enumerate(nodes):
            x, y = node.x, node.y
            field = pixels[y-103:y-25, x-23:x+24].astype(np.int16)
            red, green, blue = field.transpose(2, 0, 1)
            sides = np.maximum(blue[:, :8].mean(1), blue[:, -8:].mean(1))
            bright = ((blue > 198) & (blue-red > 32) & (green-red > 8) &
                      (blue > sides[:, None]+22))
            scores.append((np.sum(bright[:, 17:30]), index))
        (strength, position), (next_strength, _) = sorted(scores, reverse=True)[:2]
        if strength < 85 or strength < next_strength * 1.5:
            raise RecognitionError("找不到唯一的蓝色位置光柱")
        return Frame(pixels, position, self.cards(pixels), nodes, wide)

    @staticmethod
    def stage_rules_panel(pixels):
        header = pixels[105:129, 570:900].min(2)
        body = pixels[145:265, 480:970].min(2)
        return (np.mean(header > 222) > 0.66 and np.mean(body > 222) > 0.63
                and np.count_nonzero(body < 105) >= 180)

    @staticmethod
    def stage_rules_close(pixels):
        # Four white arms around the center distinguish the close mark from
        # the ordinary field-effect icon in the same position.
        white = pixels[8:33, 720:748].min(2) > 226
        return all(np.count_nonzero(white[y:y+5, x:x+5]) >= 4
                   for x, y in ((6, 6), (18, 5), (3, 17), (17, 15)))

    @staticmethod
    def combo_slots(pixels):
        slots = []
        for x in CARD_SLOTS:
            crop = pixels[645:718, x-52:x+53].astype(np.int16)
            r, g, b = crop.transpose(2, 0, 1)
            blue = (b > 105) & (b-r > 55) & (b-g > 55)
            _, _, boxes, _ = cv2.connectedComponentsWithStats(blue.astype("uint8"))
            if any(w >= 74 and 24 <= h <= 39 and area >= 1250 and
                   np.count_nonzero(crop[y:y+h, 20:85].min(axis=2) > 195) >= 70
                   for _, y, w, h, area in boxes[1:]):
                slots.append(x)
        return tuple(slots)

    @staticmethod
    def selection(pixels):
        # A selected card lifts and exposes a broad pale face behind its digit.
        cards = []
        for x in CARD_SLOTS:
            face = pixels[767:812, x-34:x+34]
            crest = pixels[658:723, x-30:x+30].astype(np.int16)
            colored = (crest.max(2)-crest.min(2) > 85) & (crest.max(2) > 125)
            if np.mean(face.min(2) > 150) > 0.65 and np.mean(colored) > 0.06:
                cards.append((x, 785))
        if len(cards) > 1:
            raise RecognitionError("画面上有多张疑似选中的牌")
        return cards[0] if cards else None

    def discard_prompt(self, pixels):
        button = pixels[612:654, 1170:1260].astype(np.int16)
        if np.mean(button[:, :, 0]-button[:, :, 1] > 60) < 0.75:
            return False
        ink = (pixels[405:443, 548:896].min(2) > 182).astype("uint8") * 255
        text = cv2.resize(ink, (87, 19), interpolation=cv2.INTER_AREA) > 50
        overlap = np.count_nonzero(text & self.discard_text)
        return overlap / max(1, np.count_nonzero(text | self.discard_text)) > 0.77


    def node_yield(self, gray, node, icon_height):
        """Read the yield printed under the current node.

        The digits sit below the icon, but how far below depends on the stage
        art, so their own ink is located first: a fixed window can clip the
        digits and match a neighboring number instead.
        """
        top = node.y + icon_height // 2 - 2
        region = gray[top:top+40, node.x-20:node.x+21] < 109
        _, _, boxes, _ = cv2.connectedComponentsWithStats(region.astype("uint8"))
        parts = [box for box in boxes[1:]
                 if 8 <= box[3] <= 26 and 2 <= box[2] <= 26 and box[4] >= 15]
        if not parts:
            return None
        tallest = max(parts, key=lambda box: box[4])
        band = [box for box in parts
                if min(tallest[1]+tallest[3], box[1]+box[3]) - max(tallest[1], box[1]) > box[3]//2]
        x0 = min(box[0] for box in band)
        x1 = max(box[0]+box[2] for box in band)
        y0 = min(box[1] for box in band)
        y1 = max(box[1]+box[3] for box in band)
        try:
            digits = self.hud_digits(region[y0:y1, x0:x1], 8)
        except RecognitionError:
            return None
        return int(digits) if digits.isdecimal() else None

    def read_hud(self, frame):
        """Read visible task rows and their independent resource counters."""
        import winocr

        image = Image.fromarray(frame.pixels).convert("L")

        def ocr(box, threshold=None):
            crop = image.crop(box)
            if threshold is not None:
                crop = Image.fromarray(np.where(np.asarray(crop) < threshold, 0, 255).astype("uint8"))
            enlarged = crop.resize((crop.width*4, crop.height*4), Image.Resampling.LANCZOS)
            paper = ImageOps.expand(enlarged, 10, 255)
            return winocr.recognize_pil_sync(paper)["text"].replace(" ", "").replace("O", "0").replace("o", "0")

        def ratio(box):
            left, top, right, bottom = box
            variations = ((box, None), (box, 160), ((left-3, top-1, right+3, bottom+2), None),
                          ((left-3, top-1, right+3, bottom+2), 155), (box, 125))
            for region, threshold in variations:
                result = re.search(r"(\d+)/(\d+)", ocr(region, threshold))
                if result:
                    progress, limit = map(int, result.groups())
                    if 0 <= progress <= limit and limit > 0:
                        return progress, limit
            try:
                digits = self.hud_digits(gray[top:bottom, left:right] < 190, 7, slash=True)
                if re.fullmatch(r"\d+/[1-9]\d*", digits):
                    progress, limit = map(int, digits.split("/"))
                    if progress <= limit:
                        return progress, limit
            except RecognitionError:
                pass
            raise RecognitionError(f"无法识别任务栏数字，区域 {box}")

        gray = np.asarray(image)
        score_strip = gray[17:72 if frame.wide else 57, 1255:1382] < 145
        big = 26 if frame.wide else 22
        _, _, boxes, _ = cv2.connectedComponentsWithStats(score_strip.astype("uint8"))
        ends = [x+w for x, _, w, h, _ in boxes[1:] if h >= big and 5 <= w <= 38]
        if not ends:
            raise RecognitionError("找不到重建值的大号数字")
        split = int(max(ends))
        score_text = self.hud_digits(score_strip[:, :split], big)
        target_text = self.hud_digits(score_strip[:, split:], 13, slash=True)
        if not score_text.isdecimal() or not re.fullmatch(r"/[1-9]\d*", target_text):
            raise RecognitionError("无法识别当前重建值和总目标")
        score, target = int(score_text), int(target_text[1:])
        icons = self.find_icons(
            frame.pixels, (1135, 80, 1293, 342 if frame.wide else 286),
            (29, 35) if frame.wide else (29, 29), 0.88
        )
        rows = []
        for node in sorted(icons, key=lambda icon: (icon.y, icon.x)):
            if not rows or abs(rows[-1][0].y - node.y) > 21:
                rows.append([])
            rows[-1].append(node)
        if not rows:
            raise RecognitionError("未识别到右上角的任务")
        tasks = []
        for row in rows:
            values = {}
            for node in row:
                if node.resource in values:
                    raise RecognitionError("同一任务中识别到重复的资源图标")
                x, y = node.x, node.y
                center_y = min(item.y for item in row)
                progress, limit = ratio((x+26, center_y-17, x+84, center_y+4))
                if not 0 <= progress <= limit or limit <= 0:
                    raise RecognitionError("识别出的任务进度超出范围")
                values[node.resource] = (progress, limit)
            y = round(sum(node.y for node in row) / len(row))
            reward = self.hud_digits(gray[y-10:y+12, 1403:1421] > 176, 9)
            if not reward.isdecimal() or int(reward) <= 0:
                raise RecognitionError(f"无法识别第 {len(tasks)+1} 行任务奖励")
            tasks.append({"progress": values, "points": int(reward)})
        current = frame.nodes[frame.position]
        base = 0 if current.blocked else self.node_yield(
            gray, current, 36 if frame.wide else 30)
        return score, target, tasks, base


def desktop_pixels(image):
    return np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))


def confirm_selection(game, vision, card, button, timeout=1.25):
    x, y = button
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pixels = desktop_pixels(game.screenshot())
        selected = vision.selection(pixels)
        region = pixels[y-31:y+31, x-38:x+38]
        if selected and abs(selected[0]-card.center[0]) < 43 and np.mean(region.min(2) > 180) > 0.035:
            return
        time.sleep(0.12)
    raise RecognitionError("选牌后未确认操作按钮亮起")


class WindowsGame:
    def __init__(self, title, follow_focus=False, stop_file=None, stop_event=None):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32")
        self.follow_focus = follow_focus
        self.stop_file = stop_file
        self.stop_event = stop_event
        self.pointer = None
        self.content = (0, 0, 0, 0)
        self.content_size = None
        self.user.SetProcessDPIAware()
        self.user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user.FindWindowW.restype = wintypes.HWND
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.IsWindow.argtypes = (wintypes.HWND,)
        self.user.IsIconic.argtypes = (wintypes.HWND,)
        self.user.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
        self.user.SetForegroundWindow.argtypes = (wintypes.HWND,)
        self.user.SetForegroundWindow.restype = wintypes.BOOL
        self.user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        self.user.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user.PeekMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                          wintypes.UINT, wintypes.UINT, wintypes.UINT)
        self.user.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
        self.kernel.GetCurrentThreadId.restype = wintypes.DWORD
        self.user.WindowFromPoint.argtypes = (wintypes.POINT,)
        self.user.WindowFromPoint.restype = wintypes.HWND
        self.user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self.user.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        self.user.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
        self.user.SendInput.restype = wintypes.UINT
        self.window = self.user.FindWindowW(None, title)
        if not self.window:
            raise RecognitionError(f"找不到游戏窗口 {title}")

    def __enter__(self):
        self.previous = self.user.GetForegroundWindow()
        try:
            self.ensure_foreground(timeout=10 if self.follow_focus else 2)
            self.bounds()
        except (RuntimeError, OSError, KeyboardInterrupt):
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.previous and self.previous != self.window and self.user.GetForegroundWindow() == self.window:
            if not self.try_foreground(self.previous):
                print("Windows 未恢复启动前的窗口。", flush=True)

    def try_foreground(self, window):
        user = self.user
        foreground = user.GetForegroundWindow()
        if foreground == window:
            return True
        if not user.IsWindow(window):
            return False
        if user.IsIconic(window):
            user.ShowWindowAsync(window, 9)  # SW_RESTORE
        user.SetForegroundWindow(window)
        if user.GetForegroundWindow() == window:
            return True

        # A launcher started by the no-activate overlay may not own the
        # foreground input queue. Attach only for the activation request.
        user.PeekMessageW(ctypes.byref(wintypes.MSG()), None, 0, 0, 0)
        current_thread = self.kernel.GetCurrentThreadId()
        owners = dict.fromkeys(user.GetWindowThreadProcessId(hwnd, None)
                               for hwnd in (foreground, window) if hwnd)
        for owner in owners:
            if owner and owner != current_thread and user.AttachThreadInput(current_thread, owner, True):
                try:
                    user.SetForegroundWindow(window)
                finally:
                    user.AttachThreadInput(current_thread, owner, False)
                if user.GetForegroundWindow() == window:
                    return True
        return False

    def ensure_foreground(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self.check_stop()
            if self.try_foreground(self.window):
                return
            if not self.user.IsWindow(self.window):
                raise RecognitionError("游戏窗口已关闭")
            if time.monotonic() >= deadline:
                raise RecognitionError("Windows 未将游戏窗口切到前台。请切到明日方舟窗口后重新开启。")
            time.sleep(0.2)

    def check_stop(self):
        if (self.user.GetAsyncKeyState(0x7B) & 0x8000 or
                self.stop_file is not None and self.stop_file.exists() or
                self.stop_event is not None and self.stop_event.is_set()):
            raise KeyboardInterrupt

    def bounds(self):
        self.check_stop()
        if self.follow_focus and self.user.GetForegroundWindow() != self.window:
            self.ensure_foreground(timeout=10)
        if self.user.GetForegroundWindow() != self.window:
            raise RecognitionError("Windows 未将游戏窗口切到前台。请切到明日方舟窗口后重试。")
        rect, origin = wintypes.RECT(), wintypes.POINT()
        if not self.user.GetClientRect(self.window, ctypes.byref(rect)) or not self.user.ClientToScreen(
            self.window, ctypes.byref(origin)
        ):
            raise RecognitionError("读取游戏窗口尺寸失败")
        # The client can be wider or taller than the 16:10 canvas and pad the
        # rest with bars; locate the canvas once per window size so clicks and
        # screenshots both address same coordinates.
        size = (rect.right, rect.bottom)
        if size != self.content_size:
            screen = ImageGrab.grab(
                bbox=(origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom),
                all_screens=True)
            content = content_box(screen)
            aspect = (content[2] - content[0]) / max(1, content[3] - content[1])
            if abs(aspect - 1.6) > 0.02:
                self.content_size = None
                raise RecognitionError("自动点击需要 16:10 的游戏画面，请把窗口调成 16:10")
            self.content, self.content_size = content, size
        left, top, right, bottom = self.content
        return origin.x + left, origin.y + top, origin.x + right, origin.y + bottom

    def screenshot(self):
        return ImageGrab.grab(bbox=self.bounds(), all_screens=True)

    def send_mouse(self, flags, x=0, y=0):
        event = Input(0, MouseInput(x, y, 0, flags, 0, 0))
        ctypes.set_last_error(0)
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise RecognitionError(f"Windows 未接受鼠标输入（错误码 {ctypes.get_last_error()}）")

    def cursor_position(self):
        point = wintypes.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            raise RecognitionError("无法读取鼠标位置")
        return point.x, point.y

    def yield_pointer(self):
        position = self.cursor_position()
        deadline = time.monotonic()
        if self.pointer is not None and position != self.pointer:
            deadline += 0.85
        while True:
            self.check_stop()
            current = self.cursor_position()
            held = any(self.user.GetAsyncKeyState(key) & 0x8000 for key in (1, 2))
            now = time.monotonic()
            if held or current != position:
                deadline = now + 0.85
                position = current
            if now >= deadline:
                return
            time.sleep(0.035)

    def move_pointer(self, point):
        self.yield_pointer()
        left, top, right, bottom = self.bounds()
        x = left + round(point[0] * (right-left) / SIZE[0])
        y = top + round(point[1] * (bottom-top) / SIZE[1])
        hit = self.user.WindowFromPoint(wintypes.POINT(x, y))
        if self.user.GetAncestor(hit, 2) != self.window:
            raise RecognitionError("点击点被其他窗口遮挡")
        if not self.user.SetCursorPos(x, y):
            ox, oy, width, height = (self.user.GetSystemMetrics(i) for i in (76, 77, 78, 79))
            self.send_mouse(0xC001, round((x-ox+0.5)*65536/width),
                            round((y-oy+0.5)*65536/height))
            time.sleep(0.05)
        actual = self.cursor_position()
        if max(abs(actual[0]-x), abs(actual[1]-y)) > 2:
            raise RecognitionError("系统报告的鼠标位置与目标不符")
        self.pointer = actual

    def click(self, point):
        while True:
            self.move_pointer(point)
            time.sleep(0.08)
            self.bounds()
            if self.cursor_position() == self.pointer:
                break
        self.send_mouse(0x0002)
        try:
            time.sleep(0.09)
        finally:
            self.send_mouse(0x0004)


def dismiss_stage_rules(game, vision, pixels):
    if not vision.stage_rules_panel(pixels):
        return pixels
    deadline = time.monotonic() + 4.0
    next_click = 0.0
    clicks = clear_frames = 0
    while time.monotonic() < deadline:
        if vision.stage_rules_panel(pixels):
            clear_frames = 0
            if clicks < 2 and time.monotonic() >= next_click and vision.stage_rules_close(pixels):
                game.click(STAGE_RULES_CLOSE)
                game.move_pointer((1040, 685))
                next_click = time.monotonic() + 0.9
                clicks += 1
        else:
            clear_frames += 1
            if clear_frames == 2:
                print("【日志】已跳过场地规则说明，开始读取地图和手牌。", flush=True)
                return pixels
        time.sleep(0.12)
        pixels = desktop_pixels(game.screenshot())
    raise RecognitionError("未能关闭开局场地规则说明")


def confirm_discard_prompt(game, vision):
    deadline = time.monotonic() + 3.0
    next_click = 0.0
    clicks = clear_frames = 0
    while time.monotonic() < deadline:
        pixels = desktop_pixels(game.screenshot())
        if vision.discard_prompt(pixels):
            clear_frames = 0
            if clicks < 2 and time.monotonic() >= next_click:
                game.click(CONFIRM_DISCARD)
                clicks += 1
                next_click = time.monotonic() + 0.8
        else:
            clear_frames += 1
            if clear_frames == 2:
                if clicks:
                    print("【日志】已确认放弃剩余手牌，等待换回合。", flush=True)
                return
        time.sleep(0.09)
    raise RecognitionError("点击确认放弃后，弹窗仍未关闭")


def wait_for(game, vision, predicate, message, timeout=8, stable=True,
             skip_stage_rules=False, confirm_discard=False):
    deadline = time.monotonic() + timeout
    previous = None
    detail = ""
    while time.monotonic() < deadline:
        image = game.screenshot()
        if skip_stage_rules:
            pixels = desktop_pixels(image)
            if vision.stage_rules_panel(pixels):
                dismiss_stage_rules(game, vision, pixels)
                previous = None
                continue
        if confirm_discard and vision.discard_prompt(desktop_pixels(image)):
            confirm_discard_prompt(game, vision)
            previous = None
            continue
        try:
            frame = vision.read(image)
            detail = f"位置 {frame.position}，手牌 {frame.hand}"
            if predicate(frame):
                if not stable or (
                    previous is not None and frame.position == previous.position
                    and frame.hand == previous.hand and same_map(previous, frame)
                ):
                    return frame
                previous = frame
            else:
                previous = None
        except RecognitionError as exc:
            detail = str(exc)
            previous = None
        time.sleep(0.14)
    raise RecognitionError(f"{message}。最后读数：{detail}")


def execute_round(game, vision, frame, action, probe_move=False):
    expected = Counter(frame.hand)
    expected[action.card] -= 1
    expected_hand = tuple(sorted(expected.elements()))
    button = BUTTONS[action.kind]
    for attempt in range(2):
        card = next((card for card in frame.cards if card.value == action.card), None)
        if card is None:
            raise RecognitionError(f"找不到需要使用的 {action.card} 点牌")
        slot = min(CARD_SLOTS, key=lambda x: abs(x-card.center[0]))
        game.click((slot, 751) if abs(slot-card.center[0]) <= 38 else card.center)
        try:
            confirm_selection(game, vision, card, button)
            break
        except RecognitionError:
            image = game.screenshot()
            selected = vision.selection(desktop_pixels(image))
            if selected:
                if abs(selected[0]-card.center[0]) > 43:
                    raise
                game.click(selected)
            game.move_pointer((1040, 685))
            fresh = wait_for(game, vision, lambda new: new.position == frame.position
                             and new.hand == frame.hand and new.settled_cards,
                             "未能确认选牌失败后的手牌", timeout=1.8, stable=False)
            if action.kind != "move" and same_layout(frame, fresh) and fresh.nodes[fresh.position].blocked:
                fresh = wait_for(
                    game, vision, lambda new: new.hand == fresh.hand and new.settled_cards
                    and new.position == fresh.position and same_map(fresh, new),
                    "未能确认当前位置的耗尽标记", timeout=1.8,
                )
                raise GatherUnavailable(fresh) from None
            if attempt:
                if probe_move:
                    raise MoveUnavailable(fresh) from None
                raise
            frame = fresh
    game.click(button)
    unexpected = None
    unchanged_since = 0.0
    source = frame.nodes[frame.position]

    def confirmed(new):
        nonlocal unexpected, unchanged_since
        if new.hand != expected_hand or not new.settled_cards or vision.selection(new.pixels) is not None:
            unexpected = None
            return False
        if new.position == action.position and same_layout(frame, new):
            unexpected = None
            return True
        # Re-read the map when the card was consumed but our predicted
        # destination does not match. The click has already taken effect.
        if action.kind != "move" or len(new.nodes) < len(frame.nodes):
            unexpected = None
            return False
        dest = new.nodes[new.position]
        if math.hypot(source.x - dest.x, source.y - dest.y) <= 24:
            unexpected = None
            return False
        now = time.monotonic()
        if unexpected is None or unexpected.position != new.position or not same_layout(unexpected, new):
            unexpected, unchanged_since = new, now
        return now - unchanged_since >= 0.7

    result = wait_for(
        game, vision, confirmed,
        f"点击后，预期位置 {action.position}、手牌 {expected_hand} 未确认",
    )
    if unexpected is not None:
        print(f"【日志】{action.card} 点牌已消耗。重新识别后确认当前位置为 {result.position} 号点，按剩余手牌继续规划。", flush=True)
    return result


def end_round(game, vision, frame, expected_round=None):
    def marker(pixels):
        return pixels[506:560, 1260:1356].min(axis=2) < 95

    old_round = marker(frame.pixels)

    def advanced(pixels):
        if np.count_nonzero(old_round != marker(pixels)) <= 50:
            return False
        if expected_round is None:
            return not frame.hand
        try:
            return vision.read_round(replace(frame, pixels=pixels)) == expected_round
        except RecognitionError:
            return False

    if vision.discard_prompt(desktop_pixels(game.screenshot())):
        confirm_discard_prompt(game, vision)
        return
    game.click(END_ROUND)
    deadline = time.monotonic() + 1.6
    while time.monotonic() < deadline:
        image = game.screenshot()
        pixels = desktop_pixels(image)
        if vision.discard_prompt(pixels):
            confirm_discard_prompt(game, vision)
            return
        if advanced(pixels):
            return
        time.sleep(0.09)

    # Retry only while the old round is demonstrably still on screen.
    try:
        unchanged = vision.read(image)
        if (np.count_nonzero(old_round != marker(unchanged.pixels)) <= 50
                and unchanged.hand == frame.hand and unchanged.position == frame.position
                and same_map(frame, unchanged) and vision.selection(unchanged.pixels) is None):
            game.click(END_ROUND)
    except RecognitionError:
        pass
    deadline = time.monotonic() + 0.8
    while time.monotonic() < deadline:
        pixels = desktop_pixels(game.screenshot())
        if vision.discard_prompt(pixels):
            confirm_discard_prompt(game, vision)
            return
        if advanced(pixels):
            return
        time.sleep(0.09)


def deal_next(game, vision, frame, expected_round):
    end_round(game, vision, frame, expected_round)

    def next_deal(new):
        return (bool(new.cards) and new.settled_cards and vision.selection(new.pixels) is None
                and vision.read_round(new) == expected_round)

    return wait_for(game, vision, next_deal, "未确认新回合、地图及新手牌", confirm_discard=True)
