"""Supplemental T2 input check. Does the 0.01 px-per-tone drive survive quantization?
Project linear luma differences on the derivative of the known, motion-free texture.
Only valid for tiny pure horizontal shifts. This is an oracle input check, never a tracker.
"""

import numpy as np,pandas as pd

from bench import H,P,t,freq,sine,amplitude,texture
from common import save,plt,colors
if __name__=='__main__':
    x=texture()[:,:,::-1]
    rgb=np.array([.299,.587,.114])
    z=np.fft.fft(x,axis=1)
    factor=-2j*np.pi*np.fft.fftfreq(416)[None,:,None]
    deriv=np.fft.ifft(z*factor,axis=1).real[:,48:-48]@rgb
    base=x[:,48:-48]@rgb
    denom=np.sum(deriv**2)
    centered=base-base.mean()
    power=np.sum(centered**2)
    tangent=deriv-deriv.mean()-np.sum(deriv*centered)/power*centered
    norm=np.sum(tangent**2)
    def component(frame):
        gap=(frame@rgb)-base
        # The second coefficient partials out offsets and a linear contrast change.
        return np.sum(gap*deriv)/denom,np.sum(gap*tangent)/norm
    drive=sine@amplitude(1)
    assert np.max(abs(drive))<=.050001
    floating=[]; rounded=[]
    for delta in drive:
        trial=np.fft.ifft(z*np.exp(factor*delta),axis=1).real[:,48:-48]
        floating.append(component(trial))
        rounded.append(component(np.rint(trial).clip(0,255)))
    readings={'Float':floating,'8-bit':rounded}
    for name,j in [('HEVC',1),('Static HEVC',0)]:
        path=P/f'video{j}.npy'
        video=np.load(path,mmap_mode='r')
        assert video.shape==(901,320,320,3)
        readings[name]=[component(frame) for frame in video]
        assert np.sqrt(np.mean((video[0]@rgb-base)**2))<15
    design=np.column_stack([np.ones(len(t)),t,sine,np.cos(2*np.pi*t[:,None]*freq)])
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    rows=[]
    for i,(name,y) in enumerate(readings.items()):
        full=np.linalg.lstsq(design,y,rcond=None)[0]
        beta=full[:,0]
        y=np.asarray(y)[:,0]
        size=np.hypot(beta[2:7],beta[7:])
        if name=='Float': np.testing.assert_allclose(size,.01,rtol=.01)
        drive=.01 if name!='Static HEVC' else 0.
        for j,(f,a) in enumerate(zip(freq,size)):
            b,d=beta[j+2],beta[j+7]
            rows.append([name,f,drive,a,b,d,a/drive if drive else np.nan,np.degrees(np.arctan2(d,b)) if drive else np.nan,
                np.hypot(b-drive,d),full[j+2,1],full[j+7,1]])
        ax[0].plot(t[:95],(np.asarray(y)-beta[0])[:95],lw=1.2,color=colors[i])
        ax[1].plot(freq,beta[2:7],'o-',ms=4,color=colors[i],label=name)
    ax[0].set(xlabel='Time (s)',ylabel='Projected shift (px, offset removed)')
    ax[1].set(xlabel='Frequency (Hz)',ylabel='In-phase coefficient (px)',xscale='log')
    ax[1].legend(loc='lower center',bbox_to_anchor=(0,1),ncol=4,fontsize=11,frameon=False)
    df=pd.DataFrame(rows,columns=['stage','hz','drive_px','projected_px','in_phase_px','quadrature_px','gain','phase_deg','complex_error_px','adjusted_in_phase_px','adjusted_quadrature_px'])
    df.to_csv(H/'codec.csv',index=False)
    print(df.pivot(index='hz',columns='stage',values='projected_px'))
    save(fig,H/'codec.png')
