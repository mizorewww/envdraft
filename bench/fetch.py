"""Use the installed Harbor 0.28 client to fetch only named TB2 tasks."""
import asyncio
import sys
from harbor.registry.client.package import PackageDatasetClient

async def main(names):
    c = PackageDatasetClient()
    m = await c.get_dataset_metadata("terminal-bench/terminal-bench-2")
    ids = [t for t in m.task_ids if t.name in names]
    if not names:
        print(" ".join(sorted(t.name for t in m.task_ids)))
        return
    if len(ids) != len(set(names)):
        raise SystemExit("unknown task: " + str(set(names) - {t.name for t in ids}))
    await c._task_client.download_tasks(task_ids=ids, overwrite=False,
                                        dataset_versions={t: m.dataset_version_id for t in ids})
    for t in ids:
        print(t.name,t.ref)

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
