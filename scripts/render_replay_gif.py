"""Render a real historical paper-portfolio replay as an animated GIF.

python -m scripts.render_replay_gif --run-dir runs/paper_selective --out runs/paper_selective/replay.gif
Requires pandas, matplotlib, pillow. Never invents market data or trades.
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', default='runs/paper_selective')
    parser.add_argument('--out', default='runs/paper_selective/replay.gif')
    parser.add_argument('--fps', type=int, default=3)
    a = parser.parse_args()
    folder = Path(a.run_dir)
    daily = pd.read_csv(folder / 'daily_portfolio.csv')
    trades = pd.read_csv(folder / 'trades.csv')
    required = {'execution_date','portfolio_eod','spy_buyhold_eod','cash_eod'}
    if not required.issubset(daily):
        raise ValueError('Missing required daily columns: ' + str(sorted(required-set(daily))))
    daily['execution_date'] = pd.to_datetime(daily['execution_date']).dt.normalize()
    trades['execution_date'] = pd.to_datetime(trades['execution_date']).dt.normalize()
    daily = daily.sort_values('execution_date').reset_index(drop=True)
    if daily.empty:
        raise ValueError('No daily records')
    initial = float(daily.iloc[0]['initial_cash']) if 'initial_cash' in daily else float(daily.iloc[0]['portfolio_eod'])
    vals = pd.concat([daily['portfolio_eod'],daily['spy_buyhold_eod']]).astype(float)
    lo, hi = float(vals.min()), float(vals.max())
    spread = max(hi-lo, initial*0.02)
    lo -= spread*0.18
    hi += spread*0.18
    fig, ax = plt.subplots(figsize=(11,6.2))
    fig.subplots_adjust(top=0.81,bottom=0.16,left=0.1,right=0.95)

    def draw(frame):
        ax.clear()
        part = daily.iloc[:frame+1]
        current = part.iloc[-1]
        day = current['execution_date']
        today = trades[trades['execution_date']==day]
        ax.plot(part['execution_date'],part['portfolio_eod'],label='Node Zero (paper)',lw=2.6)
        ax.plot(part['execution_date'],part['spy_buyhold_eod'],label='SPY buy-and-hold',lw=2.2)
        ax.set_xlim(daily['execution_date'].iloc[0],daily['execution_date'].iloc[-1])
        ax.set_ylim(lo,hi)
        ax.set_ylabel('Portfolio value ($)')
        ax.set_xlabel('Historical execution date')
        ax.grid(alpha=0.25)
        ax.legend(loc='lower left')
        ax.tick_params(axis='x',labelrotation=20)
        action = 'HOLD — No paper trade'
        if len(today):
            action = ' | '.join(f"{row['action']} {row['ticker']} {float(row['shares']):.2f} shares" for _,row in today.iterrows())
        fig.suptitle('NODE ZERO  |  Historical Paper-Trading Simulation',fontsize=17,weight='bold',y=0.985)
        fig.text(.1,.91,f"{day.date()}   |   Day {frame+1}/{len(daily)}   |   Portfolio ${current['portfolio_eod']:,.2f}   |   SPY ${current['spy_buyhold_eod']:,.2f}",fontsize=11)
        fig.text(.1,.86,f"Decision: {action[:118]}   |   Cash ${current['cash_eod']:,.2f}",fontsize=10)
        fig.text(.1,.045,'Research replay only • Historical validation data • No real orders • Not live trading',fontsize=9,alpha=.75)

    movie = FuncAnimation(fig,draw,frames=len(daily),interval=1000/max(a.fps,1),repeat=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    movie.save(str(out),writer=PillowWriter(fps=max(a.fps,1)))
    plt.close(fig)
    print(f'Created {out} with {len(daily)} frames')

if __name__ == '__main__':
    main()
