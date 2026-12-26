"""Inverse constant mount for extractors that assume nominal anatomical axes.
R_sensor_to_world = R_nominal_to_world @ M. A row vector in sensor axes
is therefore mapped back with @M.T. No worn data enter this calculation."""
import numpy as np
from scipy.spatial.transform import Rotation
import vimu
def rot(q):
    return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
def anatomical(body,cid,name,acc,gyr,quat):
    c=vimu.load(cid)
    np.testing.assert_allclose(c['video_t'],body['video_t'],rtol=0,atol=.0002)
    data={}
    for i,sid in enumerate(vimu.SITES):
        values=body['sensors'][sid]['values']
        assert set(values)=={'Accelerometer','Gyroscope','Angles','Orientation'}
        R=rot(c['body_quat'][i])
        np.testing.assert_allclose(R,rot(values['Orientation']),atol=1.e-5)
        mounted=rot(quat[i])
        m=R[0].T@mounted[0]
        np.testing.assert_allclose(R@m,mounted,rtol=0,atol=2.e-6)
        np.testing.assert_allclose(np.linalg.det(m),1.,atol=1.e-6)
        a=acc[i]@m.T
        g=gyr[i]@m.T
        np.testing.assert_allclose(np.einsum('tij,tj->ti',R,a),np.einsum('tij,tj->ti',mounted,acc[i]),rtol=1.e-5,atol=5.e-5)
        if name!='round2':
            np.testing.assert_allclose(g,values['Gyroscope'],rtol=1.e-5,atol=2.e-5)
            # Preserve exact equality for every unmodified signal.
            g=values['Gyroscope']
        if name=='cal':
            np.testing.assert_allclose(a,values['Accelerometer'],rtol=1.e-5,atol=5.e-5)
            a=values['Accelerometer']
        data[sid]=dict(Accelerometer=a,Gyroscope=g)
    return data
