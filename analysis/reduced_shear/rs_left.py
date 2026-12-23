"""tasks with no record in OUTDIR: python rs_left.py TASKS OUTDIR > left.txt (functions without a finite aifeyn are never run)"""
import glob, sys
done = set()
for f in glob.glob(f'{sys.argv[2]}/*.jsonl'):
    for l in open(f):
        if l.endswith('}\n'):
            p = l[:60].split(',')
            done.add((int(p[0].split(':')[1]), int(p[1].split(':')[1])))
T = [tuple(map(int, l.split())) for l in open(sys.argv[1])]
sys.stdout.writelines(f'{c} {i}\n' for c, i in T if (c, i) not in done)
print(len(T), 'tasks', len(done), 'done', file=sys.stderr)
