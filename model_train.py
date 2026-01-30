import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score,mean_absolute_error

df=pd.read_csv("final_df.csv")

x=df[["name_encoded","sellertype_encoded","fuel_encoded","transmission_encoded","owner_encoded","year_scal","kmdriven_scal"]]

y=df["sellingprice_scal"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=19)

print(x_train)

print(y_test)

model=LinearRegression()

model.fit(x_train,y_train)

pre=model.predict(x_test)

result=r2_score(y_test,pre)

print("r2_score :",result*100)

print("mean_absolute_error :",mean_absolute_error(y_test,pre))

name=float(input("enter name :"))

year=float(input("enter year:"))

kmdriven=float(input("enter kmdriven :"))

fuel=float(input("enter fuel :"))

sellertype=float(input("enter sellertype :"))

transmission=float(input("enter transmission :"))

owner=float(input("enter owner :"))

price=model.predict([[name,year,kmdriven,fuel,sellertype,transmission,owner]])[0]

print("selling price :",price)