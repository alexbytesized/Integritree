import "./SearchBar.css"
import { IoSearch } from "react-icons/io5"

const SearchBar = ({ value, onChange, placeholder = "Search Transactions", label = "Search Transaction ID" }) => {
  return (
    <div className="searchBar">
      <IoSearch className="searchIcon" aria-hidden="true" />

      <input type="search" aria-label={label} placeholder={placeholder} value={value} onChange={onChange} />
    </div>
  )
}

export default SearchBar
