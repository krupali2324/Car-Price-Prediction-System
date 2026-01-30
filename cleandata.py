import pandas as pd

from sklearn.preprocessing import LabelEncoder,StandardScaler

df = pd.read_csv("dataset.csv")

print(df.isnull().sum())

df_label=df.copy()

le=LabelEncoder()

df_label['name_encoded']=le.fit_transform(df['name'])

df_label['sellertype_encoded']=le.fit_transform(df['sellertype'])

df_label['fuel_encoded']=le.fit_transform(df['fuel'])

df_label['transmission_encoded']=le.fit_transform(df['transmission'])

df_label['owner_encoded']=le.fit_transform(df['owner'])

print(df_label)

data = ["year","sellingprice","kmdriven"]

scal = StandardScaler()
scal_data = scal.fit_transform(df[data])
scall_data = pd.DataFrame(scal_data,columns=data)
print(scall_data)

df_final = pd.concat([df_label,scall_data],axis=1)
df_final.to_csv("final_df.csv",index=False)