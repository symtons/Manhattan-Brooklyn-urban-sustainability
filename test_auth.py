import ee

print("Authenticating Earth Engine...")
ee.Authenticate()

print("✅ Authentication complete!")
print("Initializing with project...")

# Replace 'YOUR-PROJECT-ID' with your actual project ID
ee.Initialize(project='pivotal-equinox-445505-b3')

print("✅ Earth Engine is ready to use!")

