
# Task 2: Phone Book Application using Dictionary and Functions

# Dictionary to store contact names and phone numbers

contacts = {}

# Function 1 : Add a new contact
def add_contact():
    name =input("Enter your name:").strip()
    number = input("Enter phone number:").strip()

# Check whether inputs are empty
    if not name or not number:
        print("Error: Name and phone number cannot be empty.")
        return

# Convert name to lowercase for case-insensitive matching
    key = name.lower()

    # Prevent duplicate contacts
    if key in contacts:
        print("Contact already exixts. Use update option.")
    else:
        contacts[key] = {"name": name, "phone": number}
        print("Contacts added successfully !")

# Function 2: Search for a contact

def search_contact():
    name = input("Enter name to search:").strip()
    key = name.lower()

    if key in contacts:
        print("Contact Found ")
        print("Name:", contacts[key]["name"])
        print("Phone Number:",contacts[key]["phone"])
    else:
        print("Error : Conatact not found.")

# Function 3: Update a contact's phone number

def update_contact():

    name = input("Enter name to update:").strip()
    key = name.lower()

    if key in contacts:
        new_number =input("Enter new phone number:").strip()

        if not new_number:
            print("Error : Phoen number cannot be empty.")
            return
        
        contacts[key]["phone"] = new_number
        print("Phone number updated successfully !")
    else:
        print("Error: Conatact not found.")

# Function 4: Delete a contact

def delete_contact():

    name=input("Enter a name to delete:").strip()

    key=name.lower()

    if key in contacts:
        del contacts[key]
        print("Contact deleted successfully!")
    else:
        print("Error: Contact not found.")

# Function 5 : Main menu

def main():
    while True:
        print("\n------PHONE BOOK ------")
        print("1. Add Contact")
        print("2. Search Contact")
        print("3. Update Phone Number")
        print("4. Delete Contact")
        print("5. Exit")

        choice =input("Enter your choice(1-5):").strip()

        if choice == "1":
            add_contact()

        elif choice == "2":
            search_contact()

        elif choice == "3":
            update_contact()

        elif choice == "4":
            delete_contact()

        elif choice == "5":
            print("Thank you for using Phone Book !")
            break

        else:
            print("Invalid choice ! please enter a number from 1 to 5.")

# Start the application
main()



