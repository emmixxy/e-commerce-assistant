import { Box, Flex, Link, Text } from '@chakra-ui/react'
import { Link as RouterLink, useLocation } from 'react-router-dom'

const Navbar = () => {
  const location = useLocation()

  const NavLink = ({ to, children }: { to: string; children: React.ReactNode }) => (
    <Link
      as={RouterLink}
      to={to}
      px={4}
      py={2}
      rounded="md"
      bg={location.pathname === to ? 'blue.500' : 'transparent'}
      color={location.pathname === to ? 'white' : 'gray.600'}
      _hover={{
        textDecoration: 'none',
        bg: location.pathname === to ? 'blue.600' : 'gray.100',
      }}
    >
      {children}
    </Link>
  )

  return (
    <Box bg="white" px={4} shadow="sm">
      <Flex h={16} alignItems="center" justifyContent="space-between">
        <Text fontSize="xl" fontWeight="bold" color="blue.500">
          E-commerce Assistant
        </Text>
        <Flex gap={2}>
          <NavLink to="/">Text Query</NavLink>
          <NavLink to="/image-query">Image Query</NavLink>
          <NavLink to="/product-image">Product Search</NavLink>
        </Flex>
      </Flex>
    </Box>
  )
}

export default Navbar 