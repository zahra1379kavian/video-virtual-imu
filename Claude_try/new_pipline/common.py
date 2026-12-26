from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ROOT = Path(__file__).resolve().parent
fm.findfont('Times New Roman', fallback_to_default=False)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.labelsize':14,
                    'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
colors=['#16658a','#c05222','#197953','#734295','#bb8d11','#474747']
def save(fig,path):
    fig.savefig(path, dpi=180,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
