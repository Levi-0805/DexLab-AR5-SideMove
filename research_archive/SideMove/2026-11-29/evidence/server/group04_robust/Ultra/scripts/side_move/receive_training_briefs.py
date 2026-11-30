"""Save and notify this desktop of the server's three native-Ultra briefs."""
import argparse,json,shutil,subprocess,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    while True:
        complete=0
        for n in (500,1000,1500):
            source=a.results/f'ultra_native_brief_{n}.json'
            folder=a.output/'briefs'/f'update-{n}'
            if (folder/'report.json').exists():complete+=1;continue
            if not source.exists():continue
            reply=json.loads(source.read_text());assert reply['id']==f'ultra_native_brief_{n}' and reply['returncode']==0
            data=json.loads(reply['stdout']);assert data['iteration']==n and data['report']['iteration']==n
            folder.mkdir(parents=True,exist_ok=True)
            preface=('> 服务器简报的本地副本。原始检查点、评估和 SHA256 记录保存在服务器 '
                     f'`/home/shizhanxu/DexLab-SideMove-Ultra-nativepd-20261126/outputs/sidemove/ultra-native-pd/briefs/update-{n}/`。\n\n')
            (folder/'brief.md').write_text(preface+data['brief'])
            (folder/'report.json').write_text(json.dumps(data['report'],ensure_ascii=False,indent=2)+'\n')
            complete+=1
            if shutil.which('notify-send'):
                try:subprocess.run(['notify-send','SideMove PPO Ultra',f'第 {n} 轮简报已生成：{folder / "brief.md"}'],timeout=10,check=False)
                except (OSError,subprocess.TimeoutExpired):pass
            print('LOCAL_BRIEF_READY',n,str(folder/'brief.md'),flush=True)
        if complete==3:return
        time.sleep(30)


if __name__=='__main__':main()
