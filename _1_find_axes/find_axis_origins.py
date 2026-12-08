from sklearn.linear_model import LinearRegression

# Use linear regression on intersection points to find x0 and z0
def find_axis_origins(intersect_points):
    zs, ys, xs = intersect_points[:,0], intersect_points[:,1], intersect_points[:,2]
    
    ## Find z0
    x, y = ys.reshape(-1,1), zs
    regression_model = LinearRegression()
    regression_model.fit(x, y)
    y_predicted = regression_model.predict(x)
    
    z0 = int(round((y_predicted[0]+y_predicted[-1])/2))
    
    ## Find x0
    y = xs
    regression_model = LinearRegression()
    regression_model.fit(x, y)
    y_predicted = regression_model.predict(x)
    
    x0 = int(round((y_predicted[0]+y_predicted[-1])/2))
    
    return (z0, x0)