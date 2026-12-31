"""Append evidence-based work events and build daily/weekly Markdown summaries."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'logs' / 'worklog.jsonl'
TZ = ZoneInfo('Asia/Ho_Chi_Minh')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def read_events():
    return [json.loads(line) for line in LOG.read_text(encoding='utf-8').splitlines() if line.strip()] if LOG.exists() else []


def append(event):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    event = {'event_id': str(uuid4()), 'recorded_at': datetime.now(TZ).isoformat(timespec='seconds'), **event}
    with LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')
    print(json.dumps(event, ensure_ascii=False))


def evidence_paths(paths):
    result = []
    for raw in paths:
        p = (ROOT / raw).resolve()
        if not p.exists():
            raise ValueError(f'Evidence does not exist: {p}')
        try:
            result.append(p.relative_to(ROOT).as_posix())
        except ValueError:
            result.append(p.as_posix())
    return result


def union_seconds(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum((end - start).total_seconds() for start, end in merged)


def markdown_report(events, title):
    starts = {e['task_id']: e for e in events if e['type'] == 'start'}
    intervals = []
    rows = []
    for e in events:
        if e['type'] not in {'finish', 'import', 'note'}:
            continue
        start = starts.get(e['task_id'])
        minutes = 'Chưa ghi nhận'
        window = 'Không ghi hồi cứu'
        if e['type'] == 'finish' and start:
            t0, t1 = datetime.fromisoformat(start['recorded_at']), datetime.fromisoformat(e['recorded_at'])
            minutes = f'{(t1-t0).total_seconds()/60:.1f} phút'
            window = f"{t0:%d/%m %H:%M:%S} đến {t1:%d/%m %H:%M:%S}"
            intervals.append((t0, t1))
        evidence = ', '.join(f'`{p}`' for p in e.get('evidence', [])) or 'Chưa có'
        summary = e.get('summary', '').replace('|', '/')
        rows.append(f"| {e['task_id']} | {e.get('owner', 'codex')} | {e.get('status', e['type'])} | {window} | {minutes} | {summary} | {evidence} |")
    lines = [f'# {title}', '', 'Thời gian theo Asia/Ho_Chi_Minh. Các khoảng dưới đây là cửa sổ phiên được quan sát, có thể gồm chờ/tạm dừng, không phải giờ làm tập trung hoặc giờ công của thành viên nhóm.', '', '| ID | Người thực hiện | Trạng thái | Bắt đầu và kết thúc (+07) | Khoảng thời gian | Kết quả | Minh chứng |', '|---|---|---|---|---|---|---|', *rows, '', f'Tổng độ dài cửa sổ đã đóng, gộp các khoảng trùng nhau: **{union_seconds(intervals)/60:.1f} phút**.', '**Thời gian làm việc tập trung chưa được xác định từ tổng cửa sổ này.** Không dùng nó để điền giờ công của nhóm.', 'Các phiên đang mở, thời gian trước khi ghi nhận và thời gian nhóm tự làm ngoài phiên không nằm trong tổng trên.', 'Không cộng tổng tuần với tổng ngày: báo cáo tuần là tổng hợp cùng các sự kiện gốc.', '']
    active = [e for key, e in starts.items() if not any(x['type'] == 'finish' and x['task_id'] == key for x in events)]
    if active:
        lines += ['Phiên còn mở: ' + ', '.join(e['task_id'] for e in active), '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ['start', 'finish', 'note', 'import']:
        p = sub.add_parser(command)
        p.add_argument('task_id')
        p.add_argument('--summary', required=True)
        p.add_argument('--owner', default='codex')
        p.add_argument('--day', type=int, default=1)
        p.add_argument('--status', default='completed' if command in {'finish', 'import'} else 'in_progress')
        p.add_argument('--evidence', nargs='*', default=[])
    p = sub.add_parser('report')
    p.add_argument('--day', type=int)
    p.add_argument('--week', type=int)
    args = parser.parse_args()
    events = read_events()
    if args.command == 'report':
        if (args.day is None) == (args.week is None):
            parser.error('Choose exactly one of --day or --week')
        if args.day is not None:
            chosen = [e for e in events if e.get('project_day') == args.day]
            target = ROOT / 'reports' / 'daily' / f'day_{args.day:02d}.md'
            title = f'Báo cáo công việc Ngày {args.day}'
        else:
            chosen = [e for e in events if (e.get('project_day', 1)-1)//7+1 == args.week]
            target = ROOT / 'reports' / 'weekly' / f'week_{args.week:02d}.md'
            title = f'Tổng hợp công việc Tuần {args.week} (lũy kế theo nhật ký)'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown_report(chosen, title), encoding='utf-8')
        print(target)
        return
    starts = [e for e in events if e['task_id'] == args.task_id and e['type'] == 'start']
    finishes = [e for e in events if e['task_id'] == args.task_id and e['type'] == 'finish']
    if args.command == 'start' and starts:
        parser.error('Task ID already started; use a new task/session ID')
    if args.command == 'finish' and (len(starts) != 1 or finishes):
        parser.error('Finish requires one open start event for this task')
    if args.command == 'finish' and (starts[0]['owner'] != args.owner or starts[0]['project_day'] != args.day):
        parser.error('Finish must use the same owner and project day as the start event')
    if args.command in {'finish', 'import'} and not args.evidence:
        parser.error('Completed work requires at least one verified evidence path')
    append({'type': args.command, 'task_id': args.task_id, 'project_day': args.day, 'owner': args.owner, 'status': args.status, 'summary': args.summary, 'evidence': evidence_paths(args.evidence)})


if __name__ == '__main__':
    main()
