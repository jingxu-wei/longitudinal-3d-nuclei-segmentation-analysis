from sklearn.linear_model import LinearRegression
import numpy as np

# Use linear regression on intersection points to find the rotation angles 
def find_rotation_angle(xs, ys, nb_fig=1) :
    
    x, y = xs.reshape(-1,1), ys

    # initialisation du modèle
    regression_model = LinearRegression()
    
    # Adapter les données (entraînement du modèle)
    regression_model.fit(x, y)
        
    phi = np.arctan(regression_model.coef_[0])
    
    return phi
